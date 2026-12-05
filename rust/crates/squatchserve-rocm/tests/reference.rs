//! The shared correctness suite on the rocm backend (runs once the backend is written).
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> cargo test -p squatchserve-rocm --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs the rocm device and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_rocm() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_rocm::RocmBackend::new().expect("open the rocm device");
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the rocm backend does not match the reference");
}

#[test]
fn stub_says_what_is_missing() {
    let e = squatchserve_rocm::RocmBackend::new().err().expect("stub returns an error");
    assert!(e.message.contains("not written yet"));
}
