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

fn reference_prompts() -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference/reference.json");
    let v = squatchserve_core::json::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ids = |p: &squatchserve_core::json::Value, k: &str| -> Vec<u32> { p.get(k).and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect() };
    v.get("prompts").and_then(|v| v.as_array()).unwrap().iter().map(|p| (p.get("id").and_then(|v| v.as_str()).unwrap().to_string(), ids(p, "prompt_ids"), ids(p, "output_ids"))).collect()
}

/// MTP drafting relies on the whole model computing a few tokens at once
/// bit for bit like one at a time, and must leave greedy output unchanged.
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_matches_greedy() {
    use squatchserve_core::backend::Backend;
    use squatchserve_core::model::{LoadOptions, Model, VerifyCkpt};
    use squatchserve_core::spec::{greedy, greedy_mtp};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let model = Model::load(dir.as_ref(), be.clone(), &LoadOptions { load_mtp: true }).unwrap();
    let prompts = reference_prompts();
    // 1. a batch of 2..=8 tokens vs the same tokens one at a time: the
    //    streams before the final mixer, every bit
    for n in [2usize, 3, 4, 8] {
        let (_, p, o) = &prompts[(n - 2) % prompts.len()];
        let toks: Vec<u32> = o.iter().cycle().take(n).cloned().collect();
        let mut a = model.new_state(p.len() + n + 1).unwrap();
        let mut b = model.new_state(p.len() + n + 1).unwrap();
        model.forward(&mut a, p, None).unwrap();
        model.forward(&mut b, p, None).unwrap();
        let (_, hs) = model.forward_verify(&mut a, &toks, &mut VerifyCkpt::default()).unwrap();
        let batch = be.to_host_f32(&hs).unwrap();
        let mut single = Vec::new();
        for &t in &toks {
            let (_, h) = model.forward_hidden(&mut b, &[t], None).unwrap();
            single.extend(be.to_host_f32(&h).unwrap());
        }
        let diff = batch.iter().zip(&single).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        eprintln!("{n} tokens at once vs one at a time: {diff} of {} values differ", batch.len());
        assert_eq!(diff, 0, "a batch of {n} tokens doesn't match one token at a time");
    }
    // 2. drafted greedy output == plain greedy output
    for (id, p, _) in &prompts {
        let (want, _) = greedy(&model, p, 48, &[]).unwrap();
        for k in [1usize, 2, 3] {
            let (got, s) = greedy_mtp(&model, p, 48, k, &[]).unwrap();
            eprintln!("{id}: {k} drafts, {} of {} accepted, same output: {}", s.accepted, s.drafted, got == want);
            assert_eq!(got, want, "{id}: drafted output ({k} drafts) differs from plain greedy");
        }
    }
}

/// NVFP4 weights (RadixArk/Qwen4-35B-A3B-NVFP4, experts in 4 bits) can't
/// match the bf16 reference as closely as FP8 does, so they are held to a
/// 4-bit tolerance: no clear-choice token may differ (differences only
/// where the reference's own top two were close) and logits stay within 8
/// of the reference. See ~/reports/cuda-speed-night1.md for the numbers.
///   SQUATCHSERVE_NVFP4_DIR=<snapshot folder> cargo test -p squatchserve-cuda --release -- --ignored nvfp4
#[test]
#[ignore = "needs an NVIDIA GPU and the NVFP4 model (SQUATCHSERVE_NVFP4_DIR)"]
fn nvfp4_within_4bit_tolerance() {
    let dir = std::env::var_os("SQUATCHSERVE_NVFP4_DIR").expect("set SQUATCHSERVE_NVFP4_DIR to the NVFP4 snapshot folder");
    let backend = squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU");
    let report = run_suite(Arc::new(backend), dir.as_ref(), None, &mut std::io::stderr()).unwrap();
    // the summary's RESULT line applies the bf16 rule; this test's rule follows
    eprintln!("{}", report.summary().replace("RESULT:", "bf16-rule result (not this test's rule):"));
    for p in &report.prompts {
        assert!(p.prompt_ids_match, "{}: prompt tokens differ", p.id);
        assert!(p.mismatches.is_empty(), "{}: a clear-choice token differs: {:?}", p.id, p.mismatches);
        assert!(p.max_logit_diff <= 8.0, "{}: logits off by {}", p.id, p.max_logit_diff);
    }
    eprintln!("NVFP4 4-bit tolerance: PASS (no clear-choice token differs, logits within 8)");
}
