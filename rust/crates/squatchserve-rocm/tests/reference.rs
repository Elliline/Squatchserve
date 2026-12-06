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
/// count this backend allows (`Backend::invariant_rows`). Run alone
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
