//! The Vulkan backend against the CPU backend (op by op) and against the
//! shared PyTorch reference (the whole model):
//!   cargo test -p squatchserve-vulkan --release -- --ignored --nocapture --test-threads=1
//!   (the suite needs SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder>)

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the vulkan device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_vulkan() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_vulkan::VulkanBackend::new().expect("open the vulkan device");
    eprintln!("{}", backend.describe());
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the vulkan backend does not match the reference");
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    eprintln!("{}", gpu.describe());
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some Vulkan ops differ from the CPU backend");
}

/// How far the prompt-sized product is from the exact answer, with the matrix
/// units (f16 cooperative matrices) and without (SQUATCHSERVE_VK_COOPMAT=0):
/// outputs whose bf16 rounding differs from the float64 sum's, rounded.
/// Model-like activations (norm-sized rows with a few large values) and
/// weights; k = 2048 and 4096.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn matrix_units_accuracy() {
    use squatchserve_core::backend::{Backend, HostData, LinearWeight};
    use squatchserve_core::numerics::{bf16_to_f32, f32_to_bf16_bits, round_bf16_f64};
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let normal = |r: &mut dyn FnMut() -> f64| (-2.0 * r().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * r()).cos();
    let run = |coopmat: bool, x: &[u16], w: &[u16], n: usize, m: usize, k: usize| -> Vec<f32> {
        // SAFETY: tests in this file don't read the environment concurrently with this.
        unsafe { std::env::set_var("SQUATCHSERVE_VK_COOPMAT", if coopmat { "1" } else { "0" }) };
        let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
        let xt = gpu.upload(HostData::Bf16(x), &[n, k]).unwrap();
        let wt = LinearWeight::Bf16(gpu.upload(HostData::Bf16(w), &[m, k]).unwrap());
        let y = gpu.linear(&xt, &wt).unwrap();
        gpu.to_host_f32(&y).unwrap()
    };
    for k in [2048usize, 4096] {
        let (n, m) = (256usize, 512usize);
        let mut x = vec![0u16; n * k];
        for (i, v) in x.iter_mut().enumerate() {
            let big = i % 97 == 0;
            *v = f32_to_bf16_bits((normal(&mut rnd) * if big { 20.0 } else { 0.7 }) as f32);
        }
        let w: Vec<u16> = (0..m * k).map(|_| f32_to_bf16_bits((normal(&mut rnd) * 0.02) as f32)).collect();
        let mut truth = vec![0f64; n * m];
        for r in 0..n {
            for c in 0..m {
                let mut s = 0f64;
                for j in 0..k {
                    s += bf16_to_f32(x[r * k + j]) as f64 * bf16_to_f32(w[c * k + j]) as f64;
                }
                truth[r * m + c] = round_bf16_f64(s);
            }
        }
        let mut flips = [0usize; 2];
        for cm in [false, true] {
            let y = run(cm, &x, &w, n, m, k);
            flips[cm as usize] = y.iter().zip(&truth).filter(|(a, b)| **a as f64 != **b).count();
            eprintln!("k {k}: {} {} of {} outputs differ from the exact sum after rounding", if cm { "matrix units" } else { "fma kernel  " }, flips[cm as usize], n * m);
        }
        // (on a GPU without f16 cooperative matrices both runs use the fma kernel)
        assert!(flips[1] <= flips[0], "the matrix units are less accurate than the fma kernel");
    }
}

/// Lossy weight formats against the exact model (perplexity, KL, top-1,
/// fact answers) and their recorded baselines; see squatchserve_core::quality.
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn quality_against_baselines() {
    let backend = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("open the GPU"));
    let (reports, worse) = squatchserve_core::quality::run_from_env(backend, &mut std::io::stderr()).unwrap();
    for r in &reports {
        eprintln!("{}", squatchserve_core::quality::line(r));
        for (id, ok, text) in &r.facts {
            if !ok {
                eprintln!("  {} {id}: fact missing in {text:?}", r.mode);
            }
        }
    }
    assert!(worse.is_empty(), "worse than the baseline: {worse:#?}");
}

/// MTP rollback: forced rejections at every position, 1-3 drafts, short and
/// long prompts; the state after the rollback must equal, bit for bit, that
/// of a sequence that only saw the kept tokens (see squatchserve_core::rollback).
#[test]
#[ignore]
fn mtp_rollback_restores_state() {
    let dir = std::env::var("SQUATCHSERVE_MODEL_DIR").expect("SQUATCHSERVE_MODEL_DIR");
    let be: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let model = squatchserve_core::model::Model::load(std::path::Path::new(&dir), be, &squatchserve_core::model::LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let cases = squatchserve_core::rollback::run(&model, &[18, 2302], 3, 4).unwrap();
    let (table, ok) = squatchserve_core::rollback::report(&cases);
    println!("{table}");
    assert!(ok, "a rollback left a different state");
}

/// MTP drafting through the engine (`Generator`) gives exactly the plain
/// greedy tokens, on a short and a 3,500-token prompt, for every draft
/// count 1-3 this backend allows (`spec_check::draft_counts`). Run alone
/// (--test-threads=1): it loads the model.
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_drafting_matches_plain_greedy() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let r = Reference::load(&reference_dir()).expect("reference");
    let short = r.prompts.iter().find(|p| p.id == "prose").expect("prose prompt").prompt_ids.clone();
    let mut long = Vec::new();
    while long.len() < 3500 {
        for p in &r.prompts {
            long.extend(p.prompt_ids.iter().chain(&p.output_ids));
        }
    }
    long.truncate(3500);
    squatchserve_core::spec_check::greedy_drafting_matches_plain(&engine, &[("short", short), ("3,500 tokens", long)], 96).unwrap();
}

/// Sampled requests with drafting have exactly the plain sampling
/// distribution (the Studio's chi-square test, squatchserve_core::spec_check).
/// SQUATCHSERVE_SPEC_RUNS replies per setting (default 600).
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_sampled_drafting_matches_plain_sampling() {
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let mut engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    // MTP whatever SQUATCHSERVE_DFLASH2 / _DRAFTER say
    engine.drafter = squatchserve_core::engine::DrafterKind::Mtp;
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// silu and sigmoid (the shaders' own exp and division) bit for bit against
/// the CPU, over the whole bf16 range: every finite bf16 value, ±inf and
/// both zeros, except denormal inputs (the GPU flushes float32 denormals
/// to zero; activations never get that small). Results that are
/// themselves denormal (silu below about -87) are compared as zero
/// for the same reason, and so is silu of the smallest normal inputs
/// (|x| < 2^-124), whose float32 result x/2 is denormal before the bf16
/// rounding. Everything else must match exactly: -0, the overflow edge
/// (|x| > 88.7, where e^-x is inf and a careless division turns 0 · inf
/// into NaN, as it once did) and silu near -88, where the divisor is so
/// large that its reciprocal is denormal (div_rn scales it first).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn silu_sigmoid_match_the_cpu_everywhere() {
    use squatchserve_core::backend::{Backend, HostData, Unary};
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    let bits: Vec<u16> = (0..=u16::MAX).filter(|&b| ((b & 0x7F80) != 0x7F80 || (b & 0x7F) == 0) && ((b & 0x7F80) != 0 || (b & 0x7F) == 0)).collect();
    let flush = |v: f32| if v.is_subnormal() { 0.0f32.copysign(v) } else { v };
    for op in [Unary::Silu, Unary::Sigmoid] {
        let (xg, xc) = (gpu.upload(HostData::Bf16(&bits), &[1, bits.len()]).unwrap(), cpu.upload(HostData::Bf16(&bits), &[1, bits.len()]).unwrap());
        let g = gpu.to_host_f32(&gpu.unary(&xg, op).unwrap()).unwrap();
        let c = cpu.to_host_f32(&cpu.unary(&xc, op).unwrap()).unwrap();
        let bad: Vec<(u16, f32, f32)> = bits.iter().zip(g.iter().zip(&c)).filter(|(_, (a, b))| flush(**a).to_bits() != flush(**b).to_bits()).map(|(&x, (&a, &b))| (x, a, b)).collect();
        eprintln!("{op:?}: {} of {} inputs differ; first: {:?}", bad.len(), bits.len(), bad.iter().take(8).map(|&(x, a, b)| (squatchserve_core::numerics::bf16_to_f32(x), a, b)).collect::<Vec<_>>());
        assert!(bad.iter().all(|&(_, a, b)| !a.is_nan() && !b.is_nan()), "{op:?}: NaN");
        let tiny = |x: u16| squatchserve_core::numerics::bf16_to_f32(x).abs() < 2.0f32.powi(-124);
        let real: Vec<_> = bad.iter().filter(|&&(x, a, _)| !(op == Unary::Silu && tiny(x) && a == 0.0)).collect();
        assert!(real.is_empty(), "{op:?}: {} inputs round differently from the CPU: {real:?}", real.len());
    }
}

/// `linear_unary` with the chain fused into the matrix-vector kernels
/// (halo-speed-3) gives the same bits as `linear` followed by a separate
/// `unary_chain`, for bf16, int8 and int4 weights, 1-8 rows, and the chains
/// the model uses (hyper-connection reads, the shared expert's gate).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn linear_unary_fused_matches_separate() {
    use squatchserve_core::backend::{Backend, HostData, LinearWeight, Unary};
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let bf = |v: f32| squatchserve_core::numerics::f32_to_bf16_bits(v);
    let chains: [&[Unary]; 4] = [
        &[Unary::Scale(0.25), Unary::Sigmoid, Unary::Scale(2.0)],
        &[Unary::Scale(0.25), Unary::Silu],
        &[Unary::Sigmoid],
        &[Unary::Silu, Unary::Scale(3.0)],
    ];
    let mut checked = 0;
    for &(m, k) in &[(8usize, 8192usize), (256, 2048), (1, 2048), (2048, 512), (8192, 256)] {
        let wv: Vec<u16> = (0..m * k).map(|_| bf(rnd() * 0.08)).collect();
        let wbytes: Vec<u8> = wv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut weights = vec![("bf16", LinearWeight::Bf16(gpu.upload(HostData::Bf16(&wv), &[m, k]).unwrap()))];
        for bits in [8u32, 4] {
            let (q, sc) = squatchserve_core::model::quantize_int(&wbytes, m, k, bits, 128);
            let w = LinearWeight::Quant {
                w: gpu.upload(HostData::U8(&q), &[m, q.len() / m]).unwrap(),
                scale: gpu.upload(HostData::F32(&sc), &[m, k / 128]).unwrap(),
                bits,
                group: 128,
                cols: k,
            };
            weights.push((if bits == 8 { "int8" } else { "int4" }, w));
        }
        for (name, w) in &weights {
            for n in 1..=8usize {
                let xv: Vec<u16> = (0..n * k).map(|_| bf(rnd() * 4.0)).collect();
                let x = gpu.upload(HostData::Bf16(&xv), &[n, k]).unwrap();
                for ops in chains {
                    let fused = gpu.to_host_f32(&gpu.linear_unary(&x, w, ops).unwrap()).unwrap();
                    let sep = gpu.to_host_f32(&gpu.unary_chain(&gpu.linear(&x, w).unwrap(), ops).unwrap()).unwrap();
                    let diff = fused.iter().zip(&sep).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(diff, 0, "{name} {m}x{k}, {n} row(s), {ops:?}: {diff} of {} values differ", fused.len());
                    checked += 1;
                }
            }
        }
    }
    eprintln!("{checked} cases, all bit for bit the same");
}

/// Up to `invariant_rows()` rows at once give, bit for bit, what each row
/// gives alone (the fused ops, both expert kinds, DeltaNet and attention
/// token by token): what MTP verification relies on.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn small_batches_are_batch_invariant() {
    use squatchserve_core::backend::Backend;
    let gpu: Arc<dyn Backend> = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    for rows in 2..=gpu.invariant_rows() {
        let results = squatchserve_core::conformance::batch_invariance(gpu.clone(), rows).unwrap();
        eprintln!("{rows} rows:\n{}", squatchserve_core::conformance::report(&results));
        assert!(results.iter().all(|r| r.ok), "{rows} rows at once give different bits than one at a time");
        // the model's 8 experts per token: up to 64 routes (ROUTE_GEMV_MAX)
        let m = squatchserve_core::conformance::batch_invariance_moe(gpu.clone(), rows, 8).unwrap();
        eprintln!("{}: {} of {} values differ", m.op, m.off, m.elements);
        assert!(m.ok, "{}: rows at once give different bits than one at a time", m.op);
    }
    // an FP8 linear runs one "route" per row, all on one weight: 8 rows at
    // once, each row summed exactly as alone
    use squatchserve_core::backend::{HostData, LinearWeight};
    let (m, k) = (512usize, 2048usize);
    let w: Vec<u8> = (0..m * k).map(|i| ((i * 37 + i / 7) % 251) as u8 & 0x7E).collect();
    let sc: Vec<f32> = (0..(m / 128) * (k / 128)).map(|i| 0.01 + 0.001 * i as f32).collect();
    let lw = LinearWeight::Fp8Block { w: gpu.upload(HostData::U8(&w), &[m, k]).unwrap(), scale: gpu.upload(HostData::F32(&sc), &[m / 128, k / 128]).unwrap(), block: [128, 128] };
    let xs: Vec<u16> = (0..8 * k).map(|i| squatchserve_core::numerics::f32_to_bf16_bits(((i * 7919) % 1000) as f32 / 250.0 - 2.0)).collect();
    let x = gpu.upload(HostData::Bf16(&xs), &[8, k]).unwrap();
    let all = gpu.to_host_f32(&gpu.linear(&x, &lw).unwrap()).unwrap();
    for r in 0..8 {
        let xr = gpu.upload(HostData::Bf16(&xs[r * k..(r + 1) * k]), &[1, k]).unwrap();
        let one = gpu.to_host_f32(&gpu.linear(&xr, &lw).unwrap()).unwrap();
        assert!(one.iter().zip(&all[r * m..(r + 1) * m]).all(|(a, b)| a.to_bits() == b.to_bits()), "fp8 linear, 8 rows: row {r} differs from the row alone");
    }
    eprintln!("fp8 linear, 8 rows at once: every row bit for bit as alone");
}

/// The engine with the DFlash2 drafter (SQUATCHSERVE_DFLASH2_DIR) loaded
/// next to the model, and the drafter's three test prompts (as on CUDA): a
/// short chat prompt, a code prompt and a ~2,000-token one.
fn dflash2_engine() -> (squatchserve_core::engine::Engine, Vec<(&'static str, Vec<u32>)>) {
    use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
    use squatchserve_core::engine::{Engine, GenRequest};
    use squatchserve_core::json::Value;
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::{reference_dir, Reference};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let ddir = std::env::var_os("SQUATCHSERVE_DFLASH2_DIR").expect("set SQUATCHSERVE_DFLASH2_DIR to the DFlash2 drafter's folder");
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
    let mut engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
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
    assert!(r.prompts.iter().any(|p| !p.prompt_ids.is_empty() || !p.output_ids.is_empty()), "the reference has no tokens to build the long prompt from");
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
/// and a ~2,000-token prompt, for block sizes 3, 4, 6 and 8
/// (SQUATCHSERVE_DFLASH2_BLOCKS, comma-separated, to check fewer), with the
/// drafter as loaded and with whole blocks and the whole head. A block the
/// backend can't check row-invariantly is an error, not a skip. Run alone
/// (--test-threads=1): it loads the model.
#[test]
#[ignore = "needs the GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_drafting_matches_plain_greedy() {
    let (mut engine, prompts) = dflash2_engine();
    let n: usize = std::env::var("SQUATCHSERVE_DFLASH2_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let blocks: Vec<usize> = std::env::var("SQUATCHSERVE_DFLASH2_BLOCKS")
        .unwrap_or_else(|_| "3,4,6,8".into())
        .split(',')
        .map(|b| b.trim().parse().expect("SQUATCHSERVE_DFLASH2_BLOCKS: block sizes, e.g. 3,4,6,8"))
        .collect();
    // read prompts in pieces (the drafter's context grows chunk by chunk),
    // and the 2,000-token prompt runs past the 2,048-token window
    engine.prefill_chunk = 768;
    squatchserve_core::spec_check::dflash_greedy_matches_plain(&mut engine, &prompts, n, &blocks).unwrap();
}

/// Picking the drafter while writing (`pick::PickDecoder`) gives exactly
/// the plain greedy tokens on a chat, a code and a ~2,000-token prompt
/// (read in pieces of 768): with the measured pick, and with the drafter
/// changed on a fixed pattern (every step, and in runs) so every hand-over
/// between MTP and DFlash2 is exercised. MTP 3 drafts (with
/// SQUATCHSERVE_MTP_CONF if set), DFlash2 7. Run alone (--test-threads=1).
#[test]
#[ignore = "needs the GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn picked_drafting_matches_plain_greedy() {
    let (engine, prompts) = dflash2_engine();
    let n: usize = std::env::var("SQUATCHSERVE_DFLASH2_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(160);
    let dr = engine.dflash.as_ref().unwrap();
    let stop: Vec<u32> = vec![];
    let (m, d) = (false, true);
    let patterns: [(&str, Vec<bool>); 5] = [
        ("measured", vec![]),
        ("every step", vec![m, d]),
        ("every step, DFlash2 first", vec![d, m]),
        ("runs of 3 and 2", vec![m, m, m, d, d]),
        ("runs of 1 and 4", vec![m, d, d, d, d]),
    ];
    for (name, ids) in &prompts {
        let (plain, _) = squatchserve_core::spec::greedy(&engine.model, ids, n, &stop).unwrap();
        for (pname, pat) in &patterns {
            let (out, st, tok) = squatchserve_core::pick::greedy_pick(&engine.model, dr, ids, n, 3, 7, 768, pat, &stop).unwrap();
            let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            eprintln!(
                "{name}, {pname}: {} of {} drafts kept in {} steps, MTP gave {} tokens, DFlash2 {}; same as plain for {same} of {n}",
                st.accepted, st.drafted, st.steps, tok[0], tok[1]
            );
            assert_eq!(out, plain, "{name}, {pname}: differs from plain greedy at token {same}");
            if !pat.is_empty() {
                assert!(tok[0] > 0 && tok[1] > 0, "{name}, {pname}: both drafters should have drafted");
            }
            assert!(st.accepted < st.drafted, "{name}, {pname}: no draft was rejected, so rollback went untested");
        }
    }
}

/// Sampled DFlash2 drafting has exactly the plain sampling distribution:
/// the same chi-square test as MTP's. SQUATCHSERVE_SPEC_RUNS replies per
/// setting (default 600). Run alone (--test-threads=1): it loads the model.
#[test]
#[ignore = "needs the GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_sampled_drafting_matches_plain_sampling() {
    let (mut engine, _) = dflash2_engine();
    engine.drafter = squatchserve_core::engine::DrafterKind::DFlash2;
    engine.dflash_sampled_by_mtp = false;
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// On Vulkan, with the DFlash2 folder given (SQUATCHSERVE_DFLASH2) and no
/// drafter named: DFlash2 is the default drafter (greedy requests draft with
/// it, 7 drafts; sampled ones keep MTP), or `auto` when the model is a GGUF
/// file (MTP for chat, DFlash2 for greedy code; sampled requests draft with
/// MTP). Without the folder, MTP.
/// Loads the model twice, one at a time. Run alone (--test-threads=1): it
/// changes the environment.
#[test]
#[ignore = "needs the GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_is_the_default_drafter_when_given() {
    use squatchserve_core::engine::{DrafterKind, Engine};
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::sampling::SamplingParams;
    /// Puts the variables back as they were, however the test ends.
    struct Restore(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (k, v) in &self.0 {
                // SAFETY: as below
                unsafe {
                    match v {
                        Some(v) => std::env::set_var(k, v),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let ddir = std::env::var_os("SQUATCHSERVE_DFLASH2_DIR").expect("set SQUATCHSERVE_DFLASH2_DIR to the DFlash2 drafter's folder");
    let vars = ["SQUATCHSERVE_DRAFTER", "SQUATCHSERVE_DFLASH2", "SQUATCHSERVE_DFLASH2_BLOCK", "SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED", "SQUATCHSERVE_MTP", "SQUATCHSERVE_MTP_SAMPLED", "SQUATCHSERVE_MTP_VOCAB"];
    let _restore = Restore(vars.iter().map(|&k| (k, std::env::var_os(k))).collect());
    let load = || {
        let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU"));
        Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap()
    };
    // SAFETY: run alone (--test-threads=1); nothing else reads the environment meanwhile
    unsafe {
        for k in vars {
            std::env::remove_var(k);
        }
        std::env::set_var("SQUATCHSERVE_DFLASH2", &ddir);
    }
    let mut engine = load();
    if engine.model.gguf {
        use squatchserve_core::engine::GenRequest;
        let ask = |text: &str| GenRequest {
            messages: vec![squatchserve_core::json::Value::obj([("role", squatchserve_core::json::Value::str("user")), ("content", squatchserve_core::json::Value::str(text))])],
            tools: None,
            chat: Default::default(),
            sampling: None,
            max_tokens: 1,
            stop: vec![],
        };
        let (code, chat) = (ask("Write a Python function that reverses a list."), ask("What should I cook tonight?"));
        let (greedy, sampled) = (SamplingParams::greedy(), SamplingParams::qwen_non_thinking());
        assert_eq!(engine.drafter, DrafterKind::Auto);
        assert!(engine.dflash.is_some() && !engine.dflash_sampled_by_mtp);
        assert_eq!(engine.drafter_for(&code, &greedy), DrafterKind::DFlash2);
        assert_eq!(engine.drafter_for(&chat, &greedy), DrafterKind::Mtp);
        // sampled code requests fall back to MTP (no sampled DFlash2 block)
        assert_eq!(engine.drafter_for(&code, &sampled), DrafterKind::Mtp);
        assert_eq!(engine.drafter_for(&chat, &sampled), DrafterKind::Mtp);
    } else {
        assert_eq!(engine.drafter, DrafterKind::DFlash2);
        assert!(engine.dflash.is_some() && engine.dflash_sampled_by_mtp);
        assert_eq!(engine.drafts_for(&SamplingParams::greedy()).map(|o| o.max_drafts), Some(7));
    }
    let sampled = engine.drafts_for(&SamplingParams::qwen_non_thinking()).expect("sampled requests draft");
    assert_eq!((sampled.max_drafts, sampled.adaptive, sampled.sampled), (engine.mtp_drafts_sampled, engine.mtp_adaptive_sampled, true));
    assert!(sampled.max_drafts >= 1, "Vulkan's sampled MTP default drafts");
    // the MTP decoder is what gets built (without the drafter loaded a
    // DFlash2 decoder would be refused)
    let dr = engine.dflash.take();
    engine.new_drafter(64, &sampled).expect("sampled requests build the MTP decoder");
    engine.dflash = dr;
    drop(engine);
    unsafe { std::env::remove_var("SQUATCHSERVE_DFLASH2") };
    let engine = load();
    assert_eq!(engine.drafter, DrafterKind::Mtp);
    assert!(!engine.dflash_sampled_by_mtp);
}

/// The GGUF block kernels against the CPU backend (synthetic blocks).
#[test]
#[ignore = "needs the Vulkan device"]
fn gguf_kernels_match_cpu() {
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("open the GPU");
    let cpu = squatchserve_cpu::CpuBackend::new();
    squatchserve_core::gguf_check::check(&gpu, &cpu).unwrap();
}

/// Sparse attention with the groups chosen on the GPU (`attention_topk`,
/// the decoding and draft-checking path past the indexer's budget) gives
/// bit for bit what choosing them on the host (`fused::select_groups`, as
/// before) gives: the model's shapes (16 heads, 2 KV heads, 256 wide,
/// groups of 4, 512 groups), 1 to 16 queries, contexts up to ~33,000
/// tokens, scores with many ties at the cut-off (and -0.0, NaN, infinities),
/// and real-looking distinct scores.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn gpu_group_choice_matches_the_host() {
    use squatchserve_core::backend::*;
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let (h, hkv, hd, gs, budget) = (16usize, 2usize, 256usize, 4usize, 512usize);
    let mut seed = 11u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let cases: [&[usize]; 6] = [
        &[2048],                                      // 512 complete groups: still causal
        &[2051],                                      // 513: the first choice
        &[4095, 4096, 4097, 4098],                    // a draft check across a group edge
        &[32999],                                     // ~33k context: 8,250 groups
        &[16000, 16001, 16002, 16003, 16004, 16005, 16006, 16007],
        &[9000, 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012, 9013, 9014, 2047],
    ];
    let cap = 33_008usize;
    let rnd = |next: &mut dyn FnMut() -> u32, n: usize| -> Vec<u16> { (0..n).map(|_| squatchserve_core::numerics::f32_to_bf16_bits((next() % 1000) as f32 / 250.0 - 2.0)).collect() };
    let k = rnd(&mut next, cap * hkv * hd);
    let v = rnd(&mut next, cap * hkv * hd);
    let kt = gpu.upload(HostData::Bf16(&k), &[cap, hkv * hd]).unwrap();
    let vt = gpu.upload(HostData::Bf16(&v), &[cap, hkv * hd]).unwrap();
    let vals = [0.0f32, -0.0, 0.5, 1.0, 1.5, 2.0, 2.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for (ci, positions) in cases.iter().enumerate() {
        for tied in [true, false] {
            let n = positions.len();
            let q = rnd(&mut next, n * h * hd);
            let ncols = positions.iter().map(|&p| (p + 1) / gs).max().unwrap();
            let scores: Vec<f32> = (0..n * ncols)
                .map(|_| if tied { vals[(next() % 10) as usize] } else { (next() % 1_000_000) as f32 / 1000.0 + 0.001 })
                .collect();
            let qt = gpu.upload(HostData::Bf16(&q), &[n, h * hd]).unwrap();
            let st = gpu.upload(HostData::F32(&scores), &[n, ncols]).unwrap();
            let on_gpu = gpu.attention_topk(&qt, &kt, &vt, positions, &st, budget, h, hkv, hd, gs, 0.0625).unwrap().expect("offered for up to 16 queries");
            let pos32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
            let queries = squatchserve_core::fused::select_groups(&scores, ncols, &pos32, budget, gs).unwrap();
            // the key lists themselves, in order
            let gpu_keys = gpu.group_keys_for_test(positions, &st, budget, gs, cap).unwrap();
            let host_keys: Vec<u32> = queries.iter().flat_map(|qr| selected_keys(qr, gs)).map(|p| p as u32).collect();
            assert!(gpu_keys == host_keys, "case {ci}: key lists differ ({} on the GPU, {} on the host)", gpu_keys.len(), host_keys.len());
            let on_host = gpu.attention(&qt, &kt, &vt, &queries, h, hkv, hd, gs, 0.0625).unwrap();
            let (a, b) = (gpu.to_host_f32(&on_gpu).unwrap(), gpu.to_host_f32(&on_host).unwrap());
            let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!("case {ci} ({n} queries, {ncols} groups, {}): {differ} of {} values differ", if tied { "ties" } else { "distinct" }, a.len());
            assert_eq!(differ, 0, "case {ci}: {differ} of {} values differ", a.len());
        }
    }
    // more than 16 queries of 256-wide heads: not offered (the flash kernel, host choice)
    let p17: Vec<usize> = (3000..3017).collect();
    let q = rnd(&mut next, 17 * h * hd);
    let qt = gpu.upload(HostData::Bf16(&q), &[17, h * hd]).unwrap();
    let ncols = 3017 / gs;
    let st = gpu.upload(HostData::F32(&vec![1.0f32; 17 * ncols]), &[17, ncols]).unwrap();
    assert!(gpu.attention_topk(&qt, &kt, &vt, &p17, &st, budget, h, hkv, hd, gs, 0.0625).unwrap().is_none());
}

/// Q8_0 products for prompts (`ggq80_p8`: two output rows a thread) give
/// every row bit for bit what the row alone gives (the one-row kernel), so
/// a prompt pass gives the same numbers as with the 8-row kernel. Row
/// lengths 512 and 1,024 (butterfly sums), 2,048, 4,096 and 8,192 (shared
/// memory), output counts that leave a workgroup's second rows partly or
/// wholly past the end, batch sizes with 8-row chunks and tails, with and
/// without an elementwise epilogue (silu), and a full 2,048-row chunk.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn q8_0_prompt_batches_match_rows_alone() {
    use squatchserve_core::backend::*;
    use squatchserve_core::gguf::GgmlType;
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let rows = |n: usize, k: usize, seed: u64| -> Vec<u16> {
        let mut s = seed;
        (0..n * k)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                squatchserve_core::numerics::f32_to_bf16_bits(((s >> 33) % 2001) as f32 / 1000.0 - 1.0)
            })
            .collect()
    };
    for (m, k) in [(1000usize, 512usize), (300, 1024), (777, 2048), (4096, 2048), (513, 4096), (200, 8192), (7, 2048)] {
        let b = squatchserve_core::gguf_check::weight_bytes(GgmlType::Q8_0, m, k, (m * 31 + k) as u64);
        let w = LinearWeight::Gguf { w: gpu.upload(HostData::U8(&b), &[m, b.len() / m]).unwrap(), ty: GgmlType::Q8_0, out: m, inp: k };
        for &n in &[9usize, 17, 33, 64, 65, 100, 127, 2048] {
            if n == 2048 && m != 4096 {
                continue;
            }
            let xs = rows(n, k, n as u64 * 7 + k as u64);
            let x = gpu.upload(HostData::Bf16(&xs), &[n, k]).unwrap();
            for epi in [&[][..], &[Unary::Silu][..]] {
                let all = gpu.to_host_f32(&gpu.linear_unary(&x, &w, epi).unwrap()).unwrap();
                let mut differ = 0usize;
                for r in 0..n {
                    let xr = gpu.upload(HostData::Bf16(&xs[r * k..(r + 1) * k]), &[1, k]).unwrap();
                    let one = gpu.to_host_f32(&gpu.linear_unary(&xr, &w, epi).unwrap()).unwrap();
                    differ += one.iter().zip(&all[r * m..(r + 1) * m]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
                eprintln!("q8_0 {m}x{k}, {n} rows{}: {differ} of {} values differ from the rows alone", if epi.is_empty() { "" } else { ", silu" }, n * m);
                assert_eq!(differ, 0, "q8_0 {m}x{k}, {n} rows: batches differ from rows alone");
            }
        }
    }
}

/// A prompt's GGUF experts grouped by expert (the `_routep` kernels, past
/// 64 routes) give every token bit for bit what the token alone gives (one
/// product per route): every block type, the model's shapes (gate/up of
/// 2,048: shared-memory sums; down of 512: butterfly sums), rows of 2,240,
/// 4,096 and 8,192 (128 and 256 threads a row), output counts that leave a
/// workgroup's second rows partly or wholly past the end (2,240 and 2,112
/// outputs), experts with more routes than one group holds (32), experts
/// with fewer, and an expert with a single route.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn gguf_prompt_experts_match_tokens_alone() {
    use squatchserve_core::backend::*;
    use squatchserve_core::gguf::GgmlType;
    use squatchserve_core::numerics::{bf16_to_f32, f32_to_bf16_bits};
    let gpu = squatchserve_vulkan::VulkanBackend::new().expect("Vulkan GPU");
    let gw = |ty: GgmlType, m: usize, k: usize, seed: u64| {
        let b = squatchserve_core::gguf_check::weight_bytes(ty, m, k, seed);
        LinearWeight::Gguf { w: gpu.upload(HostData::U8(&b), &[m, b.len() / m]).unwrap(), ty, out: m, inp: k }
    };
    for (gt, dt, hidden, inter) in [
        (GgmlType::Q4K, GgmlType::Q5K, 2048usize, 512usize),
        (GgmlType::Iq4Xs, GgmlType::Q6K, 2048, 512),
        (GgmlType::Q5K, GgmlType::Q8_0, 2048, 512),
        (GgmlType::Q6K, GgmlType::Iq4Xs, 512, 256),
        (GgmlType::Q8_0, GgmlType::Q4K, 512, 256),
        // gate of 2,240 (70 blocks: 128 threads a row); down of 64 (2 threads,
        // 256 rows a workgroup) to 2,240 outputs: the last workgroup's first
        // rows partly valid (rowa) and second rows partly too (rowb)
        (GgmlType::Q8_0, GgmlType::Q8_0, 2240, 64),
        // gate of 2,112: rowa partly valid, rowb wholly past the end
        (GgmlType::Q8_0, GgmlType::Q8_0, 2112, 64),
        (GgmlType::Q5K, GgmlType::Q8_0, 4096, 128),
        (GgmlType::Iq4Xs, GgmlType::Q8_0, 8192, 64),
    ] {
        let ne = 16usize;
        let experts: Vec<Expert> = (0..ne)
            .map(|e| Expert { gate: gw(gt, inter, hidden, 10 + e as u64), up: gw(gt, inter, hidden, 40 + e as u64), down: gw(dt, hidden, inter, 70 + e as u64) })
            .collect();
        let es = gpu.prepare_experts(experts).unwrap();
        let (n, top_k) = (150usize, 8usize);
        let mut s = 12345u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let x: Vec<u16> = (0..n * hidden).map(|_| f32_to_bf16_bits((next() % 2001) as f32 / 1000.0 - 1.0)).collect();
        // experts 0 and 1 in most tokens (groups of 32 and a tail), the rest spread
        let routes: Vec<Route> = (0..n)
            .flat_map(|t| {
                let mut es: Vec<u32> = vec![];
                while es.len() < top_k {
                    // expert ne - 1: token 3's last route only
                    let e = if es.len() == top_k - 1 && t == 3 { ne as u32 - 1 } else if es.len() < 2 && t % 5 != 0 { es.len() as u32 } else { next() % (ne as u32 - 1) };
                    if !es.contains(&e) {
                        es.push(e);
                    }
                }
                let w: Vec<f32> = (0..top_k).map(|_| bf16_to_f32(f32_to_bf16_bits(0.05 + (next() % 100) as f32 / 400.0))).collect();
                (0..top_k).map(move |k| Route { token: t as u32, slot: k as u32, expert: es[k], weight: w[k] }).collect::<Vec<_>>()
            })
            .collect();
        let xg = gpu.upload(HostData::Bf16(&x), &[n, hidden]).unwrap();
        let all = gpu.to_host_f32(&gpu.moe_experts(&xg, &routes, &es).unwrap()).unwrap();
        let mut differ = 0usize;
        for t in 0..n {
            let xt = gpu.upload(HostData::Bf16(&x[t * hidden..(t + 1) * hidden]), &[1, hidden]).unwrap();
            let rt: Vec<Route> = routes[t * top_k..(t + 1) * top_k].iter().map(|r| Route { token: 0, ..*r }).collect();
            let one = gpu.to_host_f32(&gpu.moe_experts(&xt, &rt, &es).unwrap()).unwrap();
            differ += one.iter().zip(&all[t * hidden..(t + 1) * hidden]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        eprintln!("experts {}/{} {hidden}x{inter}: {differ} of {} values differ from the tokens alone", gt.name(), dt.name(), n * hidden);
        assert_eq!(differ, 0, "experts {}/{}: grouped prompt experts differ from tokens alone", gt.name(), dt.name());
    }
}
