//! The shared correctness suite on the CUDA backend.
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> cargo test -p squatchserve-cuda --release -- --ignored --nocapture

use squatchserve_core::reference::run_suite;
use std::sync::Arc;

#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_cuda() {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU");
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the CUDA backend does not match the reference");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn ops_match_the_cpu_backend() {
    let gpu = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some CUDA ops differ from the CPU backend");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn small_batches_are_batch_invariant() {
    let gpu: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    for rows in [2usize, 3, 4, 8] {
        let results = squatchserve_core::conformance::batch_invariance(gpu.clone(), rows).unwrap();
        eprintln!("{rows} rows:\n{}", squatchserve_core::conformance::report(&results));
        assert!(results.iter().all(|r| r.ok), "a small-batch kernel gives different bits for {rows} rows at once");
    }
}
