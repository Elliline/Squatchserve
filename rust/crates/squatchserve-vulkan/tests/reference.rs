//! The Vulkan backend against the CPU backend (op by op) and against the
//! shared PyTorch reference (the whole model):
//!   cargo test -p squatchserve-vulkan --release -- --ignored --nocapture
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
