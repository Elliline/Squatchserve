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
