//! The Metal backend against the CPU reference (op by op) and against the
//! PyTorch reference (the shared suite).
//!   cargo test -p squatchserve-metal --release                        # ops vs CPU (seconds)
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> \
//!     cargo test -p squatchserve-metal --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_metal() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_metal::MetalBackend::new().expect("open the metal device");
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the metal backend does not match the reference");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Metal ops differ from the CPU backend");
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn mlx_quantized_ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run_affine(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Metal affine ops differ from the CPU backend");
}

/// Long key lists take the split (flash-decoding) path; compare with the CPU.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn long_attention_matches_the_cpu_backend() {
    use squatchserve_core::backend::*;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let (h, hkv, hd, cap) = (16usize, 2usize, 256usize, 3000usize);
    let mut seed = 7u64;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                squatchserve_core::numerics::f32_to_bf16_bits(((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0)
            })
            .collect()
    };
    let (k, v) = (rnd(cap * hkv * hd), rnd(cap * hkv * hd));
    let groups: Vec<u32> = (0..700u32).filter(|g| g % 3 != 1).collect();
    // 2 queries: the decoding (split) kernel; 24: the prompt kernel
    for nq in [2usize, 24] {
        let q = rnd(nq * h * hd);
        let queries: Vec<AttnQuery> = (0..nq)
            .map(|j| match j % 3 {
                0 => AttnQuery { pos: 2047 - j, keys: KeySelection::Causal },
                1 => AttnQuery { pos: 2999 - j, keys: KeySelection::Groups(Arc::new(groups.clone())) },
                _ => AttnQuery { pos: 5 + 37 * j, keys: KeySelection::Causal },
            })
            .collect();
        let run = |be: &dyn Backend| -> Vec<f32> {
            let kt = be.upload(HostData::Bf16(&k), &[cap, hkv * hd]).unwrap();
            let vt = be.upload(HostData::Bf16(&v), &[cap, hkv * hd]).unwrap();
            let qt = be.upload(HostData::Bf16(&q), &[nq, h * hd]).unwrap();
            let o = be.attention(&qt, &kt, &vt, &queries, h, hkv, hd, 4, 0.0625).unwrap();
            be.to_host_f32(&o).unwrap()
        };
        let (a, b) = (run(&gpu), run(&cpu));
        if nq == 24 {
            // the shared-head prompt kernel gives exactly what the per-head one gives
            gpu.attn_simple.store(true, std::sync::atomic::Ordering::Relaxed);
            let simple = run(&gpu);
            gpu.attn_simple.store(false, std::sync::atomic::Ordering::Relaxed);
            let same = a.iter().zip(&simple).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            assert_eq!(same, a.len(), "prompt attention kernels differ in {} values", a.len() - same);
        }
        let off = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() > (x.abs().max(y.abs()) * (1.0 / 128.0)).max(1e-3)).count();
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("attention {nq} queries: {off} of {} values off by more than a bf16 step (largest difference {worst})", a.len());
        assert!(off * 200 <= a.len(), "{nq} queries: {off} of {} values differ", a.len());
    }
}

/// Sparse attention with the groups chosen on the GPU gives exactly what
/// choosing them on the host (as the model does) gives, ties included.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn gpu_group_choice_matches_the_host() {
    use squatchserve_core::backend::*;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let (h, hkv, hd, cap, gs, budget) = (16usize, 2usize, 256usize, 5200usize, 4usize, 100usize);
    let mut seed = 11u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let k: Vec<u16> = (0..cap * hkv * hd).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 1000) as f32 / 250.0 - 2.0)).collect();
    let v: Vec<u16> = (0..cap * hkv * hd).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 1000) as f32 / 250.0 - 2.0)).collect();
    // 5101: 1,275 groups (more than one 1,024-wide block in the select)
    let positions = [5101usize, 3001, 2999, 350, 401];
    let q: Vec<u16> = (0..positions.len() * h * hd).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 1000) as f32 / 250.0 - 2.0)).collect();
    let ncols = (positions[0] + 1) / gs;
    // few distinct values: many equal scores at the cut-off (and some -0.0, NaN, inf)
    let vals = [0.0f32, -0.0, 0.5, 1.0, 1.5, 2.0, 2.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let scores: Vec<f32> = (0..positions.len() * ncols).map(|_| vals[(next() % 10) as usize]).collect();
    let kt = gpu.upload(HostData::Bf16(&k), &[cap, hkv * hd]).unwrap();
    let vt = gpu.upload(HostData::Bf16(&v), &[cap, hkv * hd]).unwrap();
    let qt = gpu.upload(HostData::Bf16(&q), &[positions.len(), h * hd]).unwrap();
    let st = gpu.upload(HostData::F32(&scores), &[positions.len(), ncols]).unwrap();
    let on_gpu = gpu.attention_topk(&qt, &kt, &vt, &positions, &st, budget, h, hkv, hd, gs, 0.0625).unwrap().expect("offered for a few queries");
    // the host's choice, as model.rs makes it
    let queries: Vec<AttnQuery> = positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let cg = (pos + 1) / gs;
            if cg <= budget {
                return AttnQuery { pos, keys: KeySelection::Causal };
            }
            let row = &scores[i * ncols..i * ncols + cg];
            let mut order: Vec<u32> = (0..cg as u32).collect();
            order.select_nth_unstable_by(budget - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            order.truncate(budget);
            AttnQuery { pos, keys: KeySelection::Groups(Arc::new(order)) }
        })
        .collect();
    let on_host = gpu.attention(&qt, &kt, &vt, &queries, h, hkv, hd, gs, 0.0625).unwrap();
    let (a, b) = (gpu.to_host_f32(&on_gpu).unwrap(), gpu.to_host_f32(&on_host).unwrap());
    let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(differ, 0, "{differ} of {} values differ", a.len());
}

/// MTP drafting gives exactly the tokens of plain greedy decoding, with 1, 2
/// and 3 drafts, for a short prompt and one of 3,500 tokens (past 2,048 the
/// indexer chooses key groups, and rejected drafts can leave half-written
/// groups behind for the rollback to clean up). Prompts are the reference
/// conversations' own tokens (varied text, so drafts are often rejected).
///   SQUATCHSERVE_MODEL_DIR=<FP8 folder> (or an MLX folder with
///   SQUATCHSERVE_MTP_DIR=<FP8 folder>) cargo test --release -p squatchserve-metal -- --ignored mtp
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_drafting_matches_plain_greedy() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    use squatchserve_core::sampling::argmax;
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir }).expect("load");
    assert!(engine.model.mtp.is_some(), "no MTP head (set SQUATCHSERVE_MTP_DIR for MLX files)");
    let r = Reference::load(&reference_dir()).expect("reference");
    let short = r.prompts.iter().find(|p| p.id == "prose").expect("prose prompt").prompt_ids.clone();
    let mut long = Vec::new();
    while long.len() < 3500 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(3500);
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let n = 96;
    for (name, ids) in [("short", &short), ("3,500 tokens", &long)] {
        let mut st = engine.model.new_state(ids.len() + n + 8).unwrap();
        let mut id = argmax(&engine.prefill(&mut st, ids, None).unwrap());
        let mut plain = vec![id];
        while plain.len() < n {
            id = argmax(&engine.model.forward(&mut st, &[id], None).unwrap());
            plain.push(id);
        }
        for drafts in 1..=3 {
            let mut st = engine.model.new_state(ids.len() + n + 8).unwrap();
            let mut dec = engine.prefill_mtp(&mut st, ids, drafts, &cancel).unwrap();
            let mut out = Vec::new();
            while out.len() < n {
                out.extend(engine.mtp_step(&mut st, &mut dec).unwrap());
            }
            out.truncate(n);
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!("{name}, {drafts} drafts: {} of {} drafts accepted; same as plain for {same} of {n} tokens", dec.accepted, dec.steps * drafts);
            assert_eq!(out, plain, "{name}, {drafts} drafts: differs from plain greedy at token {same}");
            assert!(dec.accepted < dec.steps * drafts, "{name}: no draft was ever rejected, so rollback went untested");
        }
    }
}

/// Upper tail of the chi-square distribution: P(X >= x) with `k` degrees of
/// freedom (regularized upper incomplete gamma Q(k/2, x/2)).
fn chi2_tail(x: f64, k: usize) -> f64 {
    let (a, x) = (k as f64 / 2.0, x / 2.0);
    if x <= 0.0 {
        return 1.0;
    }
    let ln_gamma = |z: f64| -> f64 {
        // Lanczos (g = 7, n = 9)
        let c = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
        let z = z - 1.0;
        let mut s = c[0];
        for (i, &ci) in c.iter().enumerate().skip(1) {
            s += ci / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
    };
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        // series for P, then Q = 1 - P
        let (mut sum, mut term, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..10_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term < sum * 1e-15 {
                break;
            }
        }
        (1.0 - front * sum).max(0.0)
    } else {
        // continued fraction for Q (Lentz)
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        front * h
    }
}

/// Two-sample chi-square test that `a` and `b` (samples of tokens) come from
/// one distribution. Tokens seen fewer than 10 times in both together are
/// pooled into one category. Returns the p-value.
fn same_distribution(a: &[u32], b: &[u32]) -> f64 {
    use std::collections::BTreeMap;
    let mut ca: BTreeMap<u32, f64> = BTreeMap::new();
    let mut cb: BTreeMap<u32, f64> = BTreeMap::new();
    for &t in a {
        *ca.entry(t).or_default() += 1.0;
    }
    for &t in b {
        *cb.entry(t).or_default() += 1.0;
    }
    let mut cats: Vec<(f64, f64)> = Vec::new();
    let mut rest = (0.0, 0.0);
    let keys: std::collections::BTreeSet<u32> = ca.keys().chain(cb.keys()).copied().collect();
    for t in keys {
        let (x, y) = (ca.get(&t).copied().unwrap_or(0.0), cb.get(&t).copied().unwrap_or(0.0));
        if x + y >= 10.0 {
            cats.push((x, y));
        } else {
            rest.0 += x;
            rest.1 += y;
        }
    }
    if rest.0 + rest.1 > 0.0 {
        cats.push(rest);
    }
    if cats.len() < 2 {
        return 1.0;
    }
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (k1, k2) = ((nb / na).sqrt(), (na / nb).sqrt());
    let stat: f64 = cats.iter().map(|&(x, y)| (k1 * x - k2 * y).powi(2) / (x + y)).sum();
    chi2_tail(stat, cats.len() - 1)
}

/// Sampled requests with drafting must give exactly the token distribution
/// plain sampling gives (speculative sampling). Many short replies with
/// fixed seeds, plain and drafted (1, 2, 3 drafts); at each position the
/// token frequencies are compared with a chi-square test. The test must
/// also tell plain sampling at temperature 1.0 from 0.8 with the same number
/// of replies, so it can see a real difference.
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_sampled_drafting_matches_plain_sampling() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::sampling::{Sampler, SamplingParams};
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir }).expect("load");
    assert!(engine.model.mtp.is_some(), "no MTP head (set SQUATCHSERVE_MTP_DIR for MLX files)");
    // a short plain-text opening with many likely continuations (cheap to
    // read again for every reply, and varied enough for the test to see
    // differences)
    let prompt = engine.tokenizer.encode("My favourite animals, in no particular order:", false);
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    let len = 6;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    // one reply of `len` tokens; drafts 0 = plain
    let reply = |params: &SamplingParams, seed: u64, drafts: usize, stats: &mut (usize, usize)| -> Vec<u32> {
        let mut s = Sampler::new(SamplingParams { seed: Some(seed), ..params.clone() });
        let mut st = engine.model.new_state(prompt.len() + len + 8).unwrap();
        let mut out = Vec::new();
        if drafts == 0 {
            let mut lg = engine.prefill(&mut st, &prompt, None).unwrap();
            loop {
                let id = s.sample(&mut lg);
                s.observe(id);
                out.push(id);
                if out.len() == len {
                    return out;
                }
                lg = engine.model.forward(&mut st, &[id], None).unwrap();
            }
        }
        let mut dec = engine.prefill_mtp_with(&mut st, &prompt, drafts, &cancel, Some(&mut s)).unwrap();
        while out.len() < len {
            for id in engine.mtp_step_sampled(&mut st, &mut dec, &mut s).unwrap() {
                s.observe(id);
                out.push(id);
            }
        }
        stats.0 += dec.accepted;
        stats.1 += dec.steps * drafts;
        out.truncate(len);
        out
    };
    let position = |replies: &[Vec<u32>], j: usize| -> Vec<u32> { replies.iter().map(|r| r[j]).collect() };
    let settings = [
        ("temperature 1.0, top-p 0.95, top-k 20", SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, ..SamplingParams::qwen_thinking() }),
        (
            "temperature 0.6, top-p 0.95, top-k 50, presence 1.5, repetition 1.1",
            SamplingParams { temperature: 0.6, top_p: 0.95, top_k: 50, presence_penalty: 1.5, repetition_penalty: 1.1, ..SamplingParams::qwen_thinking() },
        ),
    ];
    // 6 positions x 3 draft counts x 2 settings = 36 tests: fail below 0.001 / 36
    let alpha = 0.001 / 36.0;
    let mut worst = 1.0f64;
    for (name, params) in &settings {
        let mut none = (0, 0);
        let plain: Vec<Vec<u32>> = (0..runs).map(|i| reply(params, 1_000_000 + i, 0, &mut none)).collect();
        if name.starts_with("temperature 1.0") {
            // the test's power: temperature 0.8 must be told apart (a wrong check would pull the output towards the head's guesses, which differ from the main model's on about a third of tokens: a bigger change than this)
            let cooler = SamplingParams { temperature: 0.8, ..params.clone() };
            let other: Vec<Vec<u32>> = (0..runs).map(|i| reply(&cooler, 2_000_000 + i, 0, &mut none)).collect();
            let all = |v: &[Vec<u32>]| v.iter().flatten().copied().collect::<Vec<u32>>();
            let pv = same_distribution(&all(&plain), &all(&other));
            eprintln!("power check, temperature 1.0 vs 0.8 (all positions): p = {pv:.2e}");
            assert!(pv < 0.001, "the test cannot tell temperature 1.0 from 0.8 (p = {pv:.2e}): more runs needed");
        }
        for drafts in 1..=3 {
            let mut stats = (0, 0);
            let drafted: Vec<Vec<u32>> = (0..runs).map(|i| reply(params, 3_000_000 + i, drafts, &mut stats)).collect();
            let ps: Vec<f64> = (0..len).map(|j| same_distribution(&position(&plain, j), &position(&drafted, j))).collect();
            let low = ps.iter().copied().fold(1.0, f64::min);
            worst = worst.min(low);
            eprintln!(
                "{name}, {drafts} drafts: {} of {} drafts accepted; p-values by position {}",
                stats.0,
                stats.1,
                ps.iter().map(|p| format!("{p:.3}")).collect::<Vec<_>>().join(" ")
            );
            assert!(stats.0 > 0 && stats.0 < stats.1, "{name}, {drafts} drafts: acceptance and rejection must both happen");
            assert!(low > alpha, "{name}, {drafts} drafts: token frequencies differ from plain sampling (p = {low:.2e})");
        }
    }
    eprintln!("smallest p-value {worst:.4} (fails below {alpha:.1e})");
}

/// Overlapping dispatches (the default) must give exactly what running them
/// one after another gives: a missed dependency shows up here as a
/// difference. A long prompt, so host data goes through staging buffers.
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn concurrent_dispatch_matches_serial() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    use squatchserve_core::sampling::argmax;
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend.clone(), &LoadOptions { load_mtp: false, ..Default::default() }).expect("load");
    let r = Reference::load(&reference_dir()).expect("reference");
    let mut long = Vec::new();
    while long.len() < 3500 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(3500);
    let run = |concurrent: bool| -> (Vec<u32>, Vec<u32>) {
        backend.set_concurrent(concurrent).unwrap();
        let mut st = engine.model.new_state(long.len() + 40).unwrap();
        let mut logits = engine.prefill(&mut st, &long, None).unwrap();
        let mut ids = Vec::new();
        for _ in 0..24 {
            let id = argmax(&logits);
            ids.push(id);
            logits = engine.model.forward(&mut st, &[id], None).unwrap();
        }
        (ids, logits.iter().map(|v| v.to_bits()).collect())
    };
    let (ids_c, last_c) = run(true);
    let (ids_s, last_s) = run(false);
    backend.set_concurrent(true).unwrap();
    assert_eq!(ids_c, ids_s, "tokens differ between overlapping and serial dispatch");
    assert!(last_c == last_s, "logits differ between overlapping and serial dispatch");
}
