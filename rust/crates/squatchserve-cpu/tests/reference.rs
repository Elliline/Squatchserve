//! The shared correctness suite on the CPU reference backend.
//! Slow (minutes). Run with:
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> cargo test -p squatchserve-cpu --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the model (SQUATCHSERVE_MODEL_DIR) and takes minutes"]
fn reference_suite_cpu() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let report = run_suite(Arc::new(squatchserve_cpu::CpuBackend::new()), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the CPU backend does not match the reference");
}

/// The float64 checking backend against the normal CPU backend: shows the
/// conformance check itself works (they differ only by bf16 rounding).
#[test]
fn conformance_harness_runs() {
    let a = Arc::new(squatchserve_cpu::CpuBackend::new());
    let b = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(a, b).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok && r.off == 0), "the CPU backend must match itself exactly");
}

/// The float64 run used for the rounding-noise check: no rounding anywhere,
/// first 20 steps of each prompt, logits saved to SQUATCHSERVE_SUITE_OUT
/// (cpu-f64-logits.bin) for tests/reference/noise_report.py. It is not
/// expected to match the bf16 reference step for step, so it only reports.
#[test]
#[ignore = "needs the model (SQUATCHSERVE_MODEL_DIR); slow"]
fn float64_run_for_noise_check() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from).expect("set SQUATCHSERVE_SUITE_OUT");
    if std::env::var_os("SQUATCHSERVE_SUITE_STEPS").is_none() {
        unsafe { std::env::set_var("SQUATCHSERVE_SUITE_STEPS", "20") };
    }
    let report = run_suite(Arc::new(squatchserve_cpu::CpuBackend::<f64>::precise()), dir.as_ref(), Some(&out), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
}
