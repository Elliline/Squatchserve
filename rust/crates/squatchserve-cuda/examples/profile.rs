//! Decode profile for nsys: loads the model, reads a prompt, then decodes
//! `steps` tokens inside a profiler capture range.
//!   nsys profile --capture-range=cudaProfilerApi -o out \
//!     target/release/examples/profile <model_dir> [steps] [prompt_tokens]

use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let plen: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: std::env::var("MTP").is_ok(), ..Default::default() }).unwrap();
    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 37) % 5000).collect();
    let mut st = model.new_state(plen + steps + 8).unwrap();
    if std::env::var("PREFILL").is_ok() {
        // prompt-reading time, after a warm-up read of the same length
        let mut tm = squatchserve_core::model::Timings::default();
        model.forward(&mut st, &ids, None).unwrap();
        let mut st2 = model.new_state(plen + 8).unwrap();
        let t = std::time::Instant::now();
        model.forward(&mut st2, &ids, None).unwrap();
        println!("read {plen} tokens in {:.3} s", t.elapsed().as_secs_f64());
        let mut st3 = model.new_state(plen + 8).unwrap();
        let lg = model.forward(&mut st3, &ids, Some(&mut tm)).unwrap();
        let h = lg.iter().fold(0u64, |h, v| h.wrapping_mul(1099511628211).wrapping_add(v.to_bits() as u64));
        println!("logits hash {h:016x}");
        println!("{tm:?}");
        return;
    }
    let mut logits = model.forward(&mut st, &ids, None).unwrap();
    for _ in 0..4 {
        logits = model.forward(&mut st, &[argmax(&logits)], None).unwrap();
    }
    if let Ok(k) = std::env::var("MTP") {
        let k: usize = k.parse().unwrap();
        let ids2: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 37) % 5000).collect();
        squatchserve_core::spec::greedy_mtp(&model, &ids2, 16, k, &[]).unwrap();
        be.profiler(true).unwrap();
        let t = std::time::Instant::now();
        let (out, s) = squatchserve_core::spec::greedy_mtp(&model, &ids2, steps, k, &[]).unwrap();
        be.profiler(false).unwrap();
        println!("{} tokens in {:.1} ms, {:?}", out.len(), 1000.0 * t.elapsed().as_secs_f64(), s);
        return;
    }
    be.profiler(true).unwrap();
    let t = std::time::Instant::now();
    for _ in 0..steps {
        logits = model.forward(&mut st, &[argmax(&logits)], None).unwrap();
    }
    be.profiler(false).unwrap();
    println!("{steps} tokens: {:.2} ms per token", 1000.0 * t.elapsed().as_secs_f64() / steps as f64);
}
