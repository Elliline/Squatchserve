//! The Metal backend against the CPU reference (op by op) and against the
//! PyTorch reference (the shared suite).
//!   cargo test -p squatchserve-metal --release                        # ops vs CPU (seconds)
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> \
//!     cargo test -p squatchserve-metal --release -- --ignored --nocapture

// Every test here needs the Metal backend (macOS only).
#![cfg(target_os = "macos")]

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

/// Prompt GEMMs (dense and MoE) with and without the matrix units, against
/// the CPU: tiles cut short in rows and outputs, and 3- to 8-bit weights.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn prompt_gemms_with_and_without_the_matrix_units() {
    use squatchserve_core::backend::*;
    let gpu = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let cpu = squatchserve_cpu::CpuBackend::new();
    let had = gpu.nax();
    let mut seed = 23u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for (n, k, m, bits) in [(70usize, 256usize, 100usize, 3usize), (70, 512, 100, 4), (130, 1024, 200, 8), (65, 256, 64, 6), (64, 2048, 72, 5)] {
        let group = 64usize;
        let bytes: Vec<u8> = (0..m * k * bits / 8).map(|_| (next() & 0xFF) as u8).collect();
        let levels = ((1u32 << bits) - 1) as f32;
        let sc: Vec<f32> = (0..m * k / group).map(|_| (0.1 + 0.1 * (next() % 1000) as f32 / 1000.0) / levels).collect();
        let bi: Vec<f32> = sc.iter().map(|&s| -s * levels / 2.0).collect();
        let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect() };
        let (sb, bb) = (bf(&sc), bf(&bi));
        let x: Vec<u16> = (0..n * k).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 2001) as f32 / 1000.0 - 1.0)).collect();
        let run = |be: &dyn Backend| -> Vec<f32> {
            let w = LinearWeight::Affine {
                w: be.upload(HostData::U8(&bytes), &[m, k * bits / 8]).unwrap(),
                scales: be.upload(HostData::Bf16(&sb), &[m, k / group]).unwrap(),
                biases: be.upload(HostData::Bf16(&bb), &[m, k / group]).unwrap(),
                bits,
                group,
                out: m,
                inp: k,
            };
            let xt = be.upload(HostData::Bf16(&x), &[n, k]).unwrap();
            be.to_host_f32(&be.linear(&xt, &w).unwrap()).unwrap()
        };
        let b = run(&cpu);
        for nax in [true, false] {
            gpu.set_nax(nax);
            let a = run(gpu.as_ref());
            let off = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() > (x.abs().max(y.abs()) * (1.0 / 128.0)).max(1e-3)).count();
            println!("linear affine{bits} {n}x{k}->{m} (matrix units {}): {off} of {} values off by more than a bf16 step", gpu.nax(), a.len());
            assert!(a.iter().all(|v| v.is_finite()));
            assert!(off * 200 <= a.len(), "{off} of {} values differ", a.len());
        }
    }
    // the rest of the affine ops with the matrix units off (on:
    // mlx_quantized_ops_match_the_cpu_backend; these shapes don't reach the
    // matrix-unit kernels, see prompt_moe_with_and_without_the_matrix_units)
    gpu.set_nax(false);
    let results = squatchserve_core::conformance::run_affine(gpu.clone(), Arc::new(squatchserve_cpu::CpuBackend::new())).unwrap();
    gpu.set_nax(had);
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Metal affine ops differ from the CPU backend without the matrix units");
}

/// Random MLX-style affine weights (the same bytes for every backend).
fn affine_host(next: &mut impl FnMut() -> u64, m: usize, k: usize, bits: usize, group: usize) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    let bytes: Vec<u8> = (0..m * k * bits / 8).map(|_| (next() & 0xFF) as u8).collect();
    let levels = ((1u32 << bits) - 1) as f32;
    let sc: Vec<f32> = (0..m * k / group).map(|_| (0.1 + 0.1 * (next() % 1000) as f32 / 1000.0) / levels).collect();
    let bi: Vec<f32> = sc.iter().map(|&s| -s * levels / 2.0).collect();
    let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect() };
    (bytes, bf(&sc), bf(&bi))
}

fn affine_upload(be: &dyn squatchserve_core::backend::Backend, h: &(Vec<u8>, Vec<u16>, Vec<u16>), m: usize, k: usize, bits: usize, group: usize) -> squatchserve_core::backend::LinearWeight {
    use squatchserve_core::backend::HostData;
    squatchserve_core::backend::LinearWeight::Affine {
        w: be.upload(HostData::U8(&h.0), &[m, k * bits / 8]).unwrap(),
        scales: be.upload(HostData::Bf16(&h.1), &[m, k / group]).unwrap(),
        biases: be.upload(HostData::Bf16(&h.2), &[m, k / group]).unwrap(),
        bits,
        group,
        out: m,
        inp: k,
    }
}

/// The prompt-time MoE grouped GEMM (more routes than the decode kernels
/// take): 120 tokens x 3 routes, uneven so two experts get more than 64
/// routes (two tiles) and others few; gate/up 4-bit, down 5-bit; sizes that
/// fill the 64-wide tiles and sizes that don't (160 x 288, group 32). With and
/// without the matrix units, against the CPU (error measured against the
/// larger of the value and the RMS, as the op suite does for experts).
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn prompt_moe_with_and_without_the_matrix_units() {
    use squatchserve_core::backend::*;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let had = gpu.nax();
    let mut seed = 31u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for (inter, hid, group) in [(256usize, 512usize, 64usize), (160, 288, 32)] {
        let (ne, tokens) = (6usize, 120usize);
        let host: Vec<_> = (0..ne).map(|_| (affine_host(&mut next, inter, hid, 4, group), affine_host(&mut next, inter, hid, 4, group), affine_host(&mut next, hid, inter, 5, group))).collect();
        let x: Vec<u16> = (0..tokens * hid).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 2001) as f32 / 1000.0 - 1.0)).collect();
        let mut routes = Vec::new();
        for t in 0..tokens as u32 {
            // slot 0: expert 0 for 100 of the tokens; slots 1, 2 spread unevenly
            let picks = [if t % 6 == 5 { 1 } else { 0 }, 1 + (t % 3), 4 + (t % 7 == 0) as u32];
            for (s, &e) in picks.iter().enumerate() {
                routes.push(Route { token: t, slot: s as u32, expert: e, weight: squatchserve_core::numerics::round_bf16(0.2 + 0.1 * s as f32) });
            }
        }
        let run = |be: &dyn Backend| -> Vec<f32> {
            let experts = host
                .iter()
                .map(|(g, u, d)| Expert { gate: affine_upload(be, g, inter, hid, 4, group), up: affine_upload(be, u, inter, hid, 4, group), down: affine_upload(be, d, hid, inter, 5, group) })
                .collect();
            let set = be.prepare_experts(experts).unwrap();
            let xt = be.upload(HostData::Bf16(&x), &[tokens, hid]).unwrap();
            be.to_host_f32(&be.moe_experts(&xt, &routes, &set).unwrap()).unwrap()
        };
        let b = run(&cpu);
        let rms = (b.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / b.len() as f64).sqrt() as f32;
        for nax in [true, false] {
            gpu.set_nax(nax);
            let a = run(&gpu);
            let err = |x: f32, y: f32| (x - y).abs() / y.abs().max(rms);
            let off = a.iter().zip(&b).filter(|(x, y)| err(**x, **y) > 1.0 / 128.0).count();
            let worst = a.iter().zip(&b).map(|(x, y)| err(*x, *y)).fold(0f32, f32::max);
            if nax && !gpu.nax() {
                println!("matrix units not built here: that pass ran the older kernel");
            }
            println!("moe_experts {inter}x{hid} group {group} {tokens} tokens x 3 routes (matrix units {}): {off} of {} values off by more than a bf16 step of the RMS, largest {worst:.2e}", gpu.nax(), a.len());
            assert!(a.iter().all(|v| v.is_finite()));
            assert!(off * 200 <= a.len() && worst < 0.05, "{off} of {} values differ (largest {worst})", a.len());
        }
    }
    gpu.set_nax(had);
}

/// The matrix units must build on M5 and later (a Metal 4 library that
/// stops compiling would otherwise only turn the fast path off quietly).
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn matrix_units_build_on_m5_and_later() {
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let name = squatchserve_core::backend::Backend::info(&gpu).device;
    let had = gpu.nax();
    let on = gpu.set_nax(true);
    gpu.set_nax(had);
    println!("{name}: matrix-unit kernels {}", if on { "built" } else { "not built" });
    if ["M5", "M6", "M7", "M8", "M9"].iter().any(|g| name.contains(&format!("Apple {g}"))) {
        assert!(on, "the matrix-unit kernels didn't build on {name} (SQUATCHSERVE_NAX_DEBUG=1 shows why)");
    }
}

/// Long key lists take the split (flash-decoding) path; compare with the CPU.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn prompt_attention_on_the_matrix_units() {
    // a causal prompt after a cached prefix (each query's keys one run of
    // cache rows): the matrix-unit kernel where the GPU has them, compared
    // with the CPU backend, and the older prompt kernel the same way
    use squatchserve_core::backend::*;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let (h, hkv, hd, cap) = (16usize, 2usize, 256usize, 700usize);
    let mut seed = 11u64;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                squatchserve_core::numerics::f32_to_bf16_bits(((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0)
            })
            .collect()
    };
    let (k, v) = (rnd(cap * hkv * hd), rnd(cap * hkv * hd));
    // 70 queries: blocks of 32 with a short last one; key counts not multiples of 32
    let nq = 70usize;
    let q = rnd(nq * h * hd);
    let queries: Vec<AttnQuery> = (0..nq).map(|j| AttnQuery { pos: 590 + j, keys: KeySelection::Causal }).collect();
    let run = |be: &dyn Backend| -> Vec<f32> {
        let kt = be.upload(HostData::Bf16(&k), &[cap, hkv * hd]).unwrap();
        let vt = be.upload(HostData::Bf16(&v), &[cap, hkv * hd]).unwrap();
        let qt = be.upload(HostData::Bf16(&q), &[nq, h * hd]).unwrap();
        let o = be.attention(&qt, &kt, &vt, &queries, h, hkv, hd, 4, 0.0625).unwrap();
        be.to_host_f32(&o).unwrap()
    };
    let b = run(&cpu);
    let had = gpu.nax();
    for nax in [true, false] {
        gpu.set_nax(nax);
        let a = run(&gpu);
        let off = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() > (x.abs().max(y.abs()) * (1.0 / 128.0)).max(1e-3)).count();
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("prompt attention (matrix units {}): {off} of {} values off by more than a bf16 step (largest difference {worst})", gpu.nax(), a.len());
        assert!(a.iter().all(|x| x.is_finite()));
        assert!(off * 200 <= a.len(), "{off} of {} values differ", a.len());
    }
    gpu.set_nax(had);
}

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
/// conversations' own tokens; the long one ends on a question its earlier
/// text doesn't answer, so the reply is new text and drafts get rejected.
///   SQUATCHSERVE_MODEL_DIR=<FP8 folder> (or an MLX folder with
///   SQUATCHSERVE_MTP_DIR=<FP8 folder>) cargo test --release -p squatchserve-metal -- --ignored mtp
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_drafting_matches_plain_greedy() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }).expect("load");
    assert!(engine.model.mtp.is_some(), "no MTP head (set SQUATCHSERVE_MTP_DIR for MLX files)");
    let r = Reference::load(&reference_dir()).expect("reference");
    let short = r.prompts.iter().find(|p| p.id == "prose").expect("prose prompt").prompt_ids.clone();
    // The long prompt is the other reference conversations (not prose: its
    // answer must not be in the context), cut to make room for the prose
    // question at the end, so the reply is new text. Ending on repeated
    // conversations let the reply copy them and one MTP draft guess every
    // token, so no draft was rejected and rollback went untested.
    assert!(short.len() < 3500, "the prose prompt is {} tokens", short.len());
    let fill = 3500 - short.len();
    let mut long = Vec::new();
    while long.len() < fill {
        for p in r.prompts.iter().filter(|p| p.id != "prose") {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(fill);
    long.extend(&short);
    assert_eq!(long.len(), 3500);
    squatchserve_core::spec_check::greedy_drafting_matches_plain(&engine, &[("short", short), ("3,500 tokens", long)], 96).unwrap();
}

/// MTP with 4-7 drafts a step (possible on Metal since `invariant_rows` is
/// 8, through SQUATCHSERVE_MTP) gives exactly the plain greedy tokens, on
/// a short prompt and 3,500 tokens of the reference conversations repeated
/// (`mtp_drafting_matches_plain_greedy`, which checks 1-3, ends its long
/// prompt on a fresh question instead) and a code prompt. On the Studio MTP's own guesses
/// never chain past about 4 tokens (5-7 drafts keep exactly what 4 do), so
/// rows 6-8 deciding a step is shown by `dflash2_drafting_matches_plain_greedy`
/// at blocks 6 and 8 and by `mtp_rollback_restores_state`, not here; this
/// test says which it saw.
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_4_to_7_drafts_match_plain_greedy() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    use squatchserve_core::sampling::SamplingParams;
    use squatchserve_core::spec::MtpOptions;
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }).expect("load");
    assert!(engine.model.mtp.is_some(), "no MTP head (set SQUATCHSERVE_MTP_DIR for MLX files)");
    assert_eq!(engine.drafter, squatchserve_core::engine::DrafterKind::Mtp, "unset SQUATCHSERVE_DRAFTER / SQUATCHSERVE_DFLASH2: this tests MTP");
    let top = engine.model.backend.invariant_rows().saturating_sub(1).min(squatchserve_core::spec::MAX_DRAFTS);
    assert!(top >= 7, "this backend checks at most {top} drafts a step");
    let r = Reference::load(&reference_dir()).expect("reference");
    let short = r.prompts.iter().find(|p| p.id == "prose").expect("prose prompt").prompt_ids.clone();
    let mut long = Vec::new();
    while long.len() < 3500 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(3500);
    let code = {
        use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
        use squatchserve_core::json::Value;
        let req = squatchserve_core::engine::GenRequest {
            messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str("Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests."))])],
            tools: None,
            chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
            sampling: None,
            max_tokens: 1,
            stop: vec![],
        };
        engine.prompt_ids(&req).unwrap().0
    };
    let greedy = SamplingParams::greedy();
    let mut longest_runs = false;
    for (name, ids) in [("short", &short), ("3,500 tokens", &long), ("code", &code)] {
        let (plain, _) = squatchserve_core::spec_check::reply(&engine, ids, 96, &greedy, 0, None).unwrap();
        let mut kept_at_4 = 0;
        for n in 4..=7usize {
            let o = MtpOptions { max_drafts: n, adaptive: false, sampled: false };
            let (out, (acc, prop)) = squatchserve_core::spec_check::reply(&engine, ids, 96, &greedy, 0, Some(o)).unwrap();
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!("{name}, {n} drafts: {acc} of {prop} drafts accepted; same as plain for {same} of 96 tokens");
            assert_eq!(out, plain, "{name}, {n} drafts: differs from plain greedy at token {same}");
            assert!(acc < prop, "{name}, {n} drafts: no draft was ever rejected, so rollback went untested");
            // more kept with 7 drafts than with 4: some step kept a 5th or later draft
            if n == 4 {
                kept_at_4 = acc;
            } else if n == 7 && acc > kept_at_4 {
                longest_runs = true;
            }
        }
    }
    eprintln!(
        "{}",
        if longest_runs { "some step kept more than 4 drafts" } else { "no step kept more than 4 drafts: MTP's guesses don't chain that far here (rows 6-8: see the DFlash2 and rollback tests)" }
    );
}

/// MTP rollback: forced rejections at every position, 1 to `invariant_rows - 1` drafts, short and
/// long prompts; the state after the rollback must equal, bit for bit, that
/// of a sequence that only saw the kept tokens (see squatchserve_core::rollback).
/// Metal undoes rejected drafts by replaying the kept rows (DnCkpt::Replay).
#[test]
#[ignore = "needs the metal device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_rollback_restores_state() {
    use squatchserve_core::model::{LoadOptions, Model};
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let backend: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let model = Model::load(&dir, backend, &LoadOptions { load_mtp: false, ..Default::default() }).expect("load");
    // as many drafts as a step may check (invariant_rows - 1: 7 since 2026-12-15)
    let top = model.backend.invariant_rows().saturating_sub(1).min(squatchserve_core::spec::MAX_DRAFTS);
    let cases = squatchserve_core::rollback::run(&model, &[18, 2302], top, 4).unwrap();
    let (table, ok) = squatchserve_core::rollback::report(&cases);
    println!("{table}");
    assert!(ok, "a rollback left a different state");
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
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }).expect("load");
    assert!(engine.model.mtp.is_some(), "no MTP head (set SQUATCHSERVE_MTP_DIR for MLX files)");
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// Up to 8 rows at once give, bit for bit, what each row gives alone: the
/// shared check (fused ops, experts, DeltaNet and attention token by token)
/// plus the MLX affine weights the Studio's 4-bit files use (linears of 4,
/// 5 and 8 bits, and 4-bit gate/up with 5-bit down experts). Drafting
/// checks `invariant_rows()` rows a step, so this is what that number rests
/// on; it checks 8 whatever the number is now.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn rows_up_to_8_match_one_at_a_time() {
    use squatchserve_core::backend::*;
    let gpu: Arc<dyn Backend> = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    for rows in 2..=8usize {
        let results = squatchserve_core::conformance::batch_invariance(gpu.clone(), rows).unwrap();
        let bad: Vec<_> = results.iter().filter(|r| !r.ok).collect();
        assert!(bad.is_empty(), "{rows} rows at once give different bits than one at a time:\n{}", squatchserve_core::conformance::report(&results));
    }
    let mut seed = 91u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect() };
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let kmax = 4096usize;
    let xs: Vec<f32> = (0..8 * kmax).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let rows_of = |n: usize, k: usize| -> Tensor {
        let v: Vec<f32> = (0..n).flat_map(|r| xs[r * kmax..r * kmax + k].iter().copied()).collect();
        gpu.upload(HostData::Bf16(&bf(&v)), &[n, k]).unwrap()
    };
    let row = |r: usize, k: usize| -> Tensor { gpu.upload(HostData::Bf16(&bf(&xs[r * kmax..r * kmax + k])), &[1, k]).unwrap() };
    // linears: an output count that isn't a multiple of 8, and every split
    // of the inputs across simdgroups the 4/8-bit kernels choose (from the
    // shape, never from the row count): 1030 or 512 x 2048 split 8 ways,
    // 32,768 x 2048 (output-head sized) 1, 2048 x 4096 (projections back to
    // the hidden size) 4, 72 x 4096 16, 256 x 512 2; 5 and 6 bits take the
    // generic kernel
    for (m, k, bits) in [
        (1030usize, 2048usize, 4usize),
        (512, 2048, 5),
        (512, 2048, 6),
        (512, 2048, 8),
        (32768, 2048, 4),
        (32768, 2048, 8),
        (2048, 4096, 4),
        (2048, 4096, 8),
        (72, 4096, 4),
        (256, 512, 4),
    ] {
        let h = affine_host(&mut next, m, k, bits, 64);
        let w = affine_upload(gpu.as_ref(), &h, m, k, bits, 64);
        let alone: Vec<Vec<f32>> = (0..8).map(|r| gpu.to_host_f32(&gpu.linear(&row(r, k), &w).unwrap()).unwrap()).collect();
        for n in 2..=8usize {
            let all = gpu.to_host_f32(&gpu.linear(&rows_of(n, k), &w).unwrap()).unwrap();
            for r in 0..n {
                assert!(same(&all[r * m..(r + 1) * m], &alone[r]), "affine {bits}-bit linear {m}x{k}, {n} rows: row {r} differs from the row alone");
            }
        }
    }
    // experts as in the model: 8 routes per token, 512 x 2048, here over 16
    // experts so tokens share some
    let (inter, hid) = (512usize, 2048usize);
    let experts: Vec<Expert> = (0..16)
        .map(|_| Expert {
            gate: affine_upload(gpu.as_ref(), &affine_host(&mut next, inter, hid, 4, 64), inter, hid, 4, 64),
            up: affine_upload(gpu.as_ref(), &affine_host(&mut next, inter, hid, 4, 64), inter, hid, 4, 64),
            down: affine_upload(gpu.as_ref(), &affine_host(&mut next, hid, inter, 5, 64), hid, inter, 5, 64),
        })
        .collect();
    let es = gpu.prepare_experts(experts).unwrap();
    let routes_of = |t: u32, at: u32| -> Vec<Route> {
        // 8 different experts per token (odd stride over 16)
        (0..8u32).map(|s| Route { token: at, slot: s, expert: (t * 3 + s * 5) % 16, weight: squatchserve_core::numerics::round_bf16(0.05 + 0.02 * s as f32) }).collect()
    };
    let alone: Vec<Vec<f32>> = (0..8u32).map(|t| gpu.to_host_f32(&gpu.moe_experts(&row(t as usize, hid), &routes_of(t, 0), &es).unwrap()).unwrap()).collect();
    for n in 2..=8usize {
        let routes: Vec<Route> = (0..n as u32).flat_map(|t| routes_of(t, t)).collect();
        let all = gpu.to_host_f32(&gpu.moe_experts(&rows_of(n, hid), &routes, &es).unwrap()).unwrap();
        for r in 0..n {
            assert!(same(&all[r * hid..(r + 1) * hid], &alone[r]), "affine experts, {n} tokens: token {r} differs from the token alone");
        }
    }
    eprintln!("2-8 rows: every op checked gives each row bit for bit what it gives alone");
}

/// The engine with the DFlash2 drafter (SQUATCHSERVE_DFLASH2_DIR) loaded
/// next to the model (an MLX folder needs SQUATCHSERVE_MTP_DIR for the MTP
/// head), and the drafter's three test prompts, as on CUDA: a short chat
/// prompt, a code prompt and a ~2,000-token one.
fn dflash2_engine() -> (squatchserve_core::engine::Engine, Vec<(&'static str, Vec<u32>)>) {
    use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
    use squatchserve_core::engine::{Engine, GenRequest};
    use squatchserve_core::json::Value;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    let dir = std::path::PathBuf::from(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR"));
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let ddir = std::env::var_os("SQUATCHSERVE_DFLASH2_DIR").expect("set SQUATCHSERVE_DFLASH2_DIR to the DFlash2 drafter's folder");
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let mut engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }).expect("load");
    let tap = squatchserve_core::dflash::tap_from_env().unwrap();
    engine.dflash = Some(squatchserve_core::dflash::DFlash2::load(std::path::Path::new(&ddir), &engine.model, tap).unwrap());
    let chat = |msg: &str| {
        let req = GenRequest {
            messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
            tools: None,
            chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
            sampling: None,
            max_tokens: 1,
            stop: vec![],
        };
        engine.prompt_ids(&req).unwrap().0
    };
    let short = chat("A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.");
    let code = chat("Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.");
    let r = Reference::load(&reference_dir()).expect("reference");
    let mut long = Vec::new();
    while long.len() < 2000 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(2000);
    (engine, vec![("chat", short), ("code", code), ("2,000 tokens", long)])
}

/// DFlash2 drafting gives exactly the plain greedy tokens on a chat, a code
/// and a ~2,000-token prompt, at block sizes 3, 4, 6 and 8 (or the list in
/// SQUATCHSERVE_DFLASH2_TEST_BLOCKS). A block bigger than this backend
/// checks (`invariant_rows`) fails the test rather than being skipped.
///   SQUATCHSERVE_MODEL_DIR=<MLX folder> SQUATCHSERVE_MTP_DIR=<FP8 folder> \
///   SQUATCHSERVE_DFLASH2_DIR=<drafter> cargo test --release -p squatchserve-metal -- --ignored --test-threads=1 dflash2
#[test]
#[ignore = "needs the metal device, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_drafting_matches_plain_greedy() {
    let (mut engine, prompts) = dflash2_engine();
    let n: usize = std::env::var("SQUATCHSERVE_DFLASH2_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let blocks: Vec<usize> = std::env::var("SQUATCHSERVE_DFLASH2_TEST_BLOCKS")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.split(',').filter(|b| !b.trim().is_empty()).map(|b| b.trim().parse().expect("SQUATCHSERVE_DFLASH2_TEST_BLOCKS: block sizes, comma-separated")).collect())
        .unwrap_or_else(|| vec![3, 4, 6, 8]);
    // read prompts in pieces (the drafter's context grows chunk by chunk),
    // and the 2,000-token prompt runs past the 2,048-token window
    engine.prefill_chunk = 768;
    squatchserve_core::spec_check::dflash_greedy_matches_plain(&mut engine, &prompts, n, &blocks).unwrap();
}

/// Sampled DFlash2 drafting has exactly the plain sampling distribution
/// (the same chi-square test as MTP's).
#[test]
#[ignore = "needs the metal device, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_sampled_drafting_matches_plain_sampling() {
    let (mut engine, _) = dflash2_engine();
    engine.drafter = squatchserve_core::engine::DrafterKind::DFlash2;
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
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

/// The GPU argmax picks exactly what the host's `sampling::argmax` picks:
/// the first index of the strict maximum, NaN never, 0 when nothing is
/// above -inf. Rows of several widths (not multiples of the thread count),
/// with ties, NaNs, infinities and maxima at either end.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn argmax_rows_matches_the_host() {
    use squatchserve_core::backend::{Backend, HostData};
    use squatchserve_core::numerics::f32_to_bf16_bits;
    let gpu = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let mut seed = 7u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for &cols in &[1usize, 3, 31, 1000, 1025, 4097, 248_320] {
        let mut rows: Vec<Vec<f32>> = Vec::new();
        // random values from a small set (many ties)
        rows.push((0..cols).map(|_| (next() % 7) as f32 - 3.0).collect());
        // the maximum at the last index only
        let mut v: Vec<f32> = (0..cols).map(|_| -1.0).collect();
        v[cols - 1] = 2.0;
        rows.push(v);
        // NaNs everywhere but a few values; a NaN where the maximum would be
        let mut v: Vec<f32> = (0..cols).map(|i| if i % 3 == 0 { f32::NAN } else { (next() % 5) as f32 }).collect();
        v[0] = f32::NAN;
        rows.push(v);
        // all NaN; all -inf; -inf with one +inf
        rows.push(vec![f32::NAN; cols]);
        rows.push(vec![f32::NEG_INFINITY; cols]);
        let mut v = vec![f32::NEG_INFINITY; cols];
        v[cols / 2] = f32::INFINITY;
        rows.push(v);
        let n = rows.len();
        let flat: Vec<u16> = rows.iter().flatten().map(|&x| f32_to_bf16_bits(x)).collect();
        let x = gpu.upload(HostData::Bf16(&flat), &[n, cols]).unwrap();
        let got = gpu.argmax_rows(&x).unwrap();
        for (r, row) in rows.iter().enumerate() {
            // the host compares the bf16 values (as the logits are bf16)
            let back: Vec<f32> = row.iter().map(|&x| squatchserve_core::numerics::bf16_to_f32(f32_to_bf16_bits(x))).collect();
            assert_eq!(got[r], squatchserve_core::sampling::argmax(&back), "cols {cols}, row {r}");
        }
    }
}

/// The prompt delta rule (`delta_rule_128_wide`, more rows than a drafting
/// check) agrees with the exact token-by-token kernel within rounding (its
/// sums run in another order), output and state, at the model's head
/// counts, for 37 and 300 tokens; a check-sized step (8 rows) still takes
/// the exact kernel, bit for bit.
#[test]
fn wide_delta_rule_agrees_with_the_exact_kernel() {
    use squatchserve_core::backend::*;
    let metal = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let gpu: &dyn Backend = metal.as_ref();
    let mut seed = 31337u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect() };
    let (hk, hv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let cq = 2 * hk * dk + hv * dv;
    // a non-zero starting state (tests the wide kernel's state loads), and a
    // 5-row exact call after the main one (tests handing state between them)
    let st0: Vec<f32> = (0..hv * dk * dv).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 0.05).collect();
    let mk = |n: usize, next: &mut dyn FnMut() -> u64| {
        let q: Vec<f32> = (0..n * cq).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let a: Vec<f32> = (0..n * hv).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let b: Vec<f32> = (0..n * hv).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let qkv = gpu.upload(HostData::Bf16(&bf(&q)), &[n, cq]).unwrap();
        let (at, bt) = (gpu.upload(HostData::Bf16(&bf(&a)), &[n, hv]).unwrap(), gpu.upload(HostData::Bf16(&bf(&b)), &[n, hv]).unwrap());
        let alog = gpu.upload(HostData::Bf16(&bf(&(0..hv).map(|i| (0.5 + i as f32 * 0.03).ln()).collect::<Vec<_>>())), &[hv]).unwrap();
        let dtb = gpu.upload(HostData::Bf16(&bf(&vec![0.1f32; hv])), &[hv]).unwrap();
        let (g, beta) = gpu.deltanet_gates(&at, &bt, &alog, &dtb).unwrap();
        (qkv, g, beta)
    };
    let (qkv5, g5, beta5) = mk(5, &mut next);
    for n in [8usize, 37, 300] {
        let (qkv, g, beta) = mk(n, &mut next);
        let mut res = Vec::new();
        for wide in [false, true] {
            metal.wide_delta.store(wide, std::sync::atomic::Ordering::Relaxed);
            let st = gpu.upload(HostData::F32(&st0), &[hv, dk, dv]).unwrap();
            metal.start_trace();
            let ot = gpu.delta_rule(&qkv, &g, &beta, &st, hk, hv, dk, dv).unwrap();
            let kernels: Vec<String> = metal.take_trace().into_iter().map(|t| t.0).collect();
            assert_eq!(kernels.iter().any(|k| k == "delta_rule_128_wide"), wide && n > 8, "{n} rows, wide {wide}: kernels {kernels:?}");
            // the state straight after the main call, then (handed on) after 5 exact rows
            let mut o = gpu.to_host_f32(&ot).unwrap();
            let s_main = gpu.to_host_f32(&st).unwrap();
            let o5 = gpu.delta_rule(&qkv5, &g5, &beta5, &st, hk, hv, dk, dv).unwrap();
            o.extend(gpu.to_host_f32(&o5).unwrap());
            res.push((o, s_main, gpu.to_host_f32(&st).unwrap()));
        }
        metal.wide_delta.store(true, std::sync::atomic::Ordering::Relaxed);
        let (e, w) = (&res[0], &res[1]);
        if n <= 8 {
            let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same(&e.0, &w.0) && same(&e.1, &w.1) && same(&e.2, &w.2), "{n} rows must take the exact kernel");
            continue;
        }
        let rel = |x: &[f32], y: &[f32]| -> f64 {
            let num: f64 = x.iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
            (num / den.max(1e-30)).sqrt()
        };
        let (ro, rs) = (rel(&e.0, &w.0), rel(&e.1, &w.1));
        eprintln!("{n} tokens: relative RMS difference, output {ro:.2e}, state {rs:.2e}");
        assert!(e.0.iter().any(|v| *v != 0.0));
        // bf16 output: about 2^-9 relative per value at most
        assert!(ro < 4e-3, "{n} tokens: wide delta-rule output differs by {ro:.2e}");
        assert!(rs < 1e-4, "{n} tokens: wide delta-rule state differs by {rs:.2e}");
        let rh = rel(&e.2, &w.2);
        assert!(rh < 1e-4, "{n} tokens: state after the hand-off differs by {rh:.2e}");
    }
}

/// MoE routing on the GPU: the register version (`moe_route`) picks the same
/// experts with the same weight bits as the earlier one (`moe_route_scan`),
/// for random logits, heavy ties, all-equal rows, NaN, -inf and +inf, with
/// expert counts that do and don't fill the 32 lanes evenly; and the same
/// bits as the host's `fused::route` on the rows it handles the same way.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn moe_route_matches_the_earlier_kernel() {
    use squatchserve_core::backend::*;
    let metal = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let gpu: &dyn Backend = &metal;
    let mut seed = 4242u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for (ne, k, norm) in [(256usize, 8usize, true), (256, 8, false), (60, 8, true), (1024, 16, true), (8, 8, true), (33, 1, false)] {
        let mut l: Vec<f32> = Vec::new();
        let rows = 8;
        for row in 0..rows {
            for e in 0..ne {
                let r = (next() % 2001) as f32 / 1000.0 - 1.0;
                l.push(match row {
                    0 | 1 => r * 4.0,
                    2 => ((next() % 4) as f32) * 0.5,  // heavy ties
                    3 => 0.25,                          // all equal
                    4 => if e % 7 == 3 { f32::NAN } else { r },
                    5 => f32::NEG_INFINITY,
                    6 => if e == ne / 2 { f32::INFINITY } else { r },
                    _ => if e % 3 == 0 { f32::NEG_INFINITY } else { r * 8.0 },
                });
            }
        }
        let bits: Vec<u16> = l.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect();
        let t = gpu.upload(HostData::Bf16(&bits), &[rows, ne]).unwrap();
        let (e1, w1) = metal.route_for_test(&t, k, norm, false).unwrap();
        let (e0, w0) = metal.route_for_test(&t, k, norm, true).unwrap();
        assert_eq!(e1, e0, "{ne} experts, top {k}: experts differ");
        for (i, (a, b)) in w1.iter().zip(&w0).enumerate() {
            assert!(a.to_bits() == b.to_bits(), "{ne} experts, top {k}: weight {i} differs: {a} vs {b}");
        }
        // the host's routing (prompts, big verify passes) gives the same bits on
        // the rows without NaN, +inf or all -inf
        let lf: Vec<f32> = bits.iter().map(|&b| squatchserve_core::numerics::bf16_to_f32(b)).collect();
        for row in [0usize, 1, 2, 3, 7] {
            let host = squatchserve_core::fused::route(&lf[row * ne..(row + 1) * ne], 1, ne, k, norm);
            for (slot, r) in host.iter().enumerate() {
                let i = row * k + slot;
                assert_eq!(r.expert, e1[i], "{ne} experts, top {k}, row {row} slot {slot}: host picks another expert");
                assert!(r.weight.to_bits() == w1[i].to_bits(), "{ne} experts, top {k}, row {row} slot {slot}: host weight {} vs {}", r.weight, w1[i]);
            }
        }
        // sane on the ordinary rows: distinct experts, all in range
        for row in [0usize, 1, 2] {
            let mut seen = e1[row * k..(row + 1) * k].to_vec();
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), k, "{ne} experts, row {row}: repeated expert {:?}", &e1[row * k..(row + 1) * k]);
            assert!(seen.iter().all(|&e| (e as usize) < ne));
        }
    }
}

/// Sparse attention for prompts: the key groups chosen on the GPU
/// (`attention_topk`'s prompt path) give exactly the attention the host's
/// choice (`select_groups`) gives, scores with many ties included, and
/// queries both under and over the budget.
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn prompt_sparse_attention_matches_the_host_choice() {
    use squatchserve_core::backend::*;
    let metal = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let gpu: &dyn Backend = &metal;
    let mut seed = 99u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let bf = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| squatchserve_core::numerics::f32_to_bf16_bits(x)).collect() };
    let (heads, kvh, hd) = (16usize, 2usize, 256usize);
    let rows = 4340;
    let rnd = |n: usize, next: &mut dyn FnMut() -> u64| -> Vec<f32> { (0..n).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect() };
    let kc = gpu.upload(HostData::Bf16(&bf(&rnd(rows * kvh * hd, &mut next))), &[rows, kvh * hd]).unwrap();
    let vc = gpu.upload(HostData::Bf16(&bf(&rnd(rows * kvh * hd, &mut next))), &[rows, kvh * hd]).unwrap();
    // queries 200..=499 (some under the budget of 64 groups = 256 tokens),
    // 460..=759, and 4,300.. (over 1,024 groups: index_select's later passes)
    // groups of 4 (the model's) and of 6 (not dividing the 32-key tiles;
    // budget 42 groups = 252 tokens, so from 200 some queries are under it)
    for (gs, budget, p0, n) in [(4usize, 64usize, 200usize, 300usize), (4, 64, 460, 300), (4, 64, 4300, 40), (6, 42, 200, 300)] {
        let positions: Vec<u32> = (p0..p0 + n).map(|p| p as u32).collect();
        let ncols = (p0 + n) / gs;
        let q = gpu.upload(HostData::Bf16(&bf(&rnd(n * heads * hd, &mut next))), &[n, heads * hd]).unwrap();
        let gate = gpu.upload(HostData::Bf16(&bf(&rnd(n * heads * hd, &mut next))), &[n, heads * hd]).unwrap();
        // scores from 8 values, -0.0 and +0.0 among them: ties everywhere
        let sc: Vec<f32> = (0..n * ncols).map(|_| [-0.5f32, -0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(next() % 8) as usize]).collect();
        let scores = gpu.upload(HostData::F32(&sc), &[n, ncols]).unwrap();
        let mut outs = Vec::new();
        // GPU choice then host choice (both attention_gqa8): bit-identical
        metal.sparse_nax.store(false, std::sync::atomic::Ordering::Relaxed);
        for on in [true, false] {
            metal.prompt_topk.store(on, std::sync::atomic::Ordering::Relaxed);
            metal.start_trace();
            let a = gpu.attention_indexed(&q, &gate, &kc, &vc, &positions, &scores, budget, heads, kvh, hd, gs, 1.0 / 16.0).unwrap();
            let kernels: Vec<String> = metal.take_trace().into_iter().map(|t| t.0).collect();
            assert_eq!(kernels.iter().any(|k| k == "index_select"), on, "from {p0}, groups of {gs}, GPU choice {on}: kernels {kernels:?}");
            outs.push(gpu.to_host_f32(&a).unwrap());
        }
        metal.prompt_topk.store(true, std::sync::atomic::Ordering::Relaxed);
        metal.sparse_nax.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()), "from {p0}, groups of {gs}, budget {budget}: GPU and host key choices give different attention");
        assert!(outs[0].iter().any(|v| *v != 0.0));
        // on the matrix units (masked, tiles skipped): the same attention up to
        // the order of the sums
        if metal.nax() {
            metal.start_trace();
            let a = gpu.attention_indexed(&q, &gate, &kc, &vc, &positions, &scores, budget, heads, kvh, hd, gs, 1.0 / 16.0).unwrap();
            let kernels: Vec<String> = metal.take_trace().into_iter().map(|t| t.0).collect();
            assert!(kernels.iter().any(|k| k == "attention_nax_masked"), "from {p0}, groups of {gs}, budget {budget}: kernels {kernels:?}");
            let m = gpu.to_host_f32(&a).unwrap();
            let num: f64 = m.iter().zip(&outs[0]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = outs[0].iter().map(|a| (*a as f64).powi(2)).sum();
            let rel = (num / den).sqrt();
            let worst = m.iter().zip(&outs[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("from {p0}, groups of {gs}, budget {budget}: matrix-unit sparse attention vs attention_gqa8: relative RMS {rel:.2e}, largest difference {worst:.2e}");
            assert!(m.iter().all(|v| v.is_finite()), "from {p0}, groups of {gs}, budget {budget}: matrix-unit sparse attention isn't finite");
            assert!(rel < 5e-3 && worst < 2e-2, "from {p0}, groups of {gs}, budget {budget}: matrix-unit sparse attention differs by {rel:.2e} (largest {worst:.2e})");
        }
    }
}

/// The lean several-row matrix-vector kernels (drafting checks) against
/// gemv_aff, value by value: bit for bit at 2 to 17 rows, 4- and 8-bit,
/// odd output counts, short and long inputs (including input splits with an
/// odd number of blocks, so a last lone block), 1, 2 and 4 row groups per
/// threadgroup, fused ops, and every row the same as that row alone (what
/// MTP and DFlash2 checks rely on).
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn lean_multi_row_kernels_match_gemv_aff() {
    use squatchserve_core::backend::*;
    use squatchserve_core::numerics::f32_to_bf16_bits;
    let be = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    let mut seed = 57u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let bits_of = |t: &Tensor| -> Vec<u16> { be.to_host_f32(t).unwrap().iter().map(|&v| f32_to_bf16_bits(v)).collect() };
    let mut cases = 0;
    let shapes = [(7usize, 256usize, 8usize), (260, 8192, 8), (2049, 2048, 8), (512, 512, 8), (8192, 256, 8), (300, 2048, 4), (64, 4096, 4), (2048, 768, 8), (600, 1536, 8), (600, 1536, 4), (1024, 3328, 8), (8192, 768, 8), (2048, 4096, 8), (8192, 2048, 4)];
    for (m, k, bits) in shapes {
        let q: Vec<u8> = (0..m * k * bits / 8).map(|_| next() as u8).collect();
        let sc: Vec<u16> = (0..m * k / 64).map(|_| f32_to_bf16_bits(0.002 + (next() % 100) as f32 * 2e-4)).collect();
        let bi: Vec<u16> = (0..m * k / 64).map(|_| f32_to_bf16_bits(-0.1 + (next() % 100) as f32 * 2e-3)).collect();
        let w = LinearWeight::Affine {
            w: be.upload(HostData::U8(&q), &[m, k * bits / 8]).unwrap(),
            scales: be.upload(HostData::Bf16(&sc), &[m, k / 64]).unwrap(),
            biases: be.upload(HostData::Bf16(&bi), &[m, k / 64]).unwrap(),
            bits,
            group: 64,
            out: m,
            inp: k,
        };
        for n in [2usize, 3, 4, 5, 7, 8, 9, 17] {
            let xs: Vec<u16> = (0..n * k).map(|_| f32_to_bf16_bits((next() % 2000) as f32 / 1000.0 - 1.0)).collect();
            let x = be.upload(HostData::Bf16(&xs), &[n, k]).unwrap();
            for (ops, g) in [&[][..], &[Unary::Scale(0.25), Unary::Silu][..]].into_iter().flat_map(|o| [1usize, 2, 4].map(|g| (o, g))) {
                be.set_gemv_rows(g);
                be.set_gemv_lean(false);
                let old = bits_of(&be.linear_unary(&x, &w, ops).unwrap());
                be.set_gemv_lean(true);
                let new = bits_of(&be.linear_unary(&x, &w, ops).unwrap());
                assert_eq!(old, new, "lean kernel differs: {m}x{k} {bits}-bit, {n} rows, {} ops, {g} row groups", ops.len());
                for i in [0, n / 2, n - 1] {
                    let xi = be.upload(HostData::Bf16(&xs[i * k..(i + 1) * k]), &[1, k]).unwrap();
                    let alone = bits_of(&be.linear_unary(&xi, &w, ops).unwrap());
                    assert_eq!(&new[i * m..(i + 1) * m], &alone[..], "row {i} of {n} differs from the row alone ({m}x{k} {bits}-bit)");
                }
                cases += 1;
            }
        }
    }
    be.set_gemv_rows(1);
    assert_eq!(cases, shapes.len() * 8 * 2 * 3);
}

/// The decode expert kernels at 1 row per simdgroup (the default) against
/// the earlier 4 rows, value by value: bit for bit for 1 to 17 tokens and
/// every gate/up and down bit width they take (the kernels take only sizes
/// that are multiples of 512, so every row group is full).
#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs macOS")]
fn decode_experts_one_row_per_simdgroup_match_four() {
    use squatchserve_core::backend::*;
    use squatchserve_core::numerics::f32_to_bf16_bits;
    let be = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    // SQUATCHSERVE_GEMV_SIMPLE would send both runs to the general kernels
    be.gemv_simple.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut seed = 91u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    let bits_of = |t: &Tensor| -> Vec<u16> { be.to_host_f32(t).unwrap().iter().map(|&v| f32_to_bf16_bits(v)).collect() };
    let mut cases = 0;
    for (inter, hid, bgu, bd) in [(512usize, 2048usize, 4usize, 5usize), (1024, 512, 8, 8), (512, 1536, 4, 4), (1536, 1024, 8, 6)] {
        let (ne, group, k) = (16usize, 64usize, 6usize);
        let host: Vec<_> = (0..ne).map(|_| (affine_host(&mut next, inter, hid, bgu, group), affine_host(&mut next, inter, hid, bgu, group), affine_host(&mut next, hid, inter, bd, group))).collect();
        let experts = host
            .iter()
            .map(|(g, u, d)| Expert { gate: affine_upload(&be, g, inter, hid, bgu, group), up: affine_upload(&be, u, inter, hid, bgu, group), down: affine_upload(&be, d, hid, inter, bd, group) })
            .collect();
        let set = be.prepare_experts(experts).unwrap();
        assert!(set.packed.is_some(), "the experts weren't packed for the GPU kernels");
        for n in [1usize, 2, 3, 8, 17] {
            let xs: Vec<u16> = (0..n * hid).map(|_| f32_to_bf16_bits((next() % 2000) as f32 / 1000.0 - 1.0)).collect();
            let lg: Vec<u16> = (0..n * ne).map(|_| f32_to_bf16_bits((next() % 4000) as f32 / 1000.0 - 2.0)).collect();
            let x = be.upload(HostData::Bf16(&xs), &[n, hid]).unwrap();
            let logits = be.upload(HostData::Bf16(&lg), &[n, ne]).unwrap();
            be.set_moe_rows(4);
            let old = bits_of(&be.moe_routed(&x, &logits, &set, k, true).unwrap());
            be.set_moe_rows(1);
            let new = bits_of(&be.moe_routed(&x, &logits, &set, k, true).unwrap());
            assert!(new.iter().any(|&v| v != 0), "all zero output ({inter}x{hid}, {n} tokens)");
            assert_eq!(old, new, "1 row per simdgroup differs from 4: {inter}x{hid} {bgu}/{bd}-bit, {n} tokens");
            cases += 1;
        }
    }
    assert_eq!(cases, 4 * 5);
}
