//! The shared correctness suite on the ROCm backend.
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> cargo test -p squatchserve-rocm --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs an AMD GPU with ROCm and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_rocm() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_rocm::RocmBackend::new().expect("open the ROCm device");
    eprintln!("device: {}", squatchserve_core::backend::Backend::info(&backend).device);
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the ROCm backend does not match the reference");
}

#[test]
#[ignore = "needs an AMD GPU with ROCm"]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some ROCm ops differ from the CPU backend");
}

/// Lossy weight formats against the exact model (perplexity, KL, top-1,
/// fact answers) and their recorded baselines; see squatchserve_core::quality.
#[test]
#[ignore = "needs the GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn quality_against_baselines() {
    let backend = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the GPU"));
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
    let be: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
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
    let be = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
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
    let be = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// `linear_unary` with the chain fused into the matrix-vector kernels
/// (halo-speed-3) gives the same bits as `linear` followed by a separate
/// `unary_chain`, for bf16, int8 and int4 weights, 1-8 rows, and the chains
/// the model uses (hyper-connection reads, the shared expert's gate).
#[test]
#[ignore = "needs the ROCm device"]
fn linear_unary_fused_matches_separate() {
    use squatchserve_core::backend::{Backend, HostData, LinearWeight, Unary};
    let gpu = squatchserve_rocm::RocmBackend::new().expect("open the ROCm device");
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
#[ignore = "needs the ROCm device"]
fn small_batches_are_batch_invariant() {
    use squatchserve_core::backend::Backend;
    let gpu: Arc<dyn Backend> = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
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
    let be = Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the ROCm device"));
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

/// Sampled DFlash2 drafting has exactly the plain sampling distribution:
/// the same chi-square test as MTP's. SQUATCHSERVE_SPEC_RUNS replies per
/// setting (default 600). Run alone (--test-threads=1): it loads the model.
#[test]
#[ignore = "needs the GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_sampled_drafting_matches_plain_sampling() {
    let (mut engine, _) = dflash2_engine();
    engine.drafter = squatchserve_core::engine::DrafterKind::DFlash2;
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// The GGUF block kernels against the CPU backend (synthetic blocks).
#[test]
#[ignore = "needs the ROCm device"]
fn gguf_kernels_match_cpu() {
    let gpu = squatchserve_rocm::RocmBackend::new().expect("open the ROCm device");
    let cpu = squatchserve_cpu::CpuBackend::new();
    squatchserve_core::gguf_check::check(&gpu, &cpu).unwrap();
}
