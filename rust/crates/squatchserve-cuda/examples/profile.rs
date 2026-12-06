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
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false }).unwrap();
    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 37) % 5000).collect();
    let mut st = model.new_state(plen + steps + 8).unwrap();
    let mut logits = model.forward(&mut st, &ids, None).unwrap();
    for _ in 0..4 {
        logits = model.forward(&mut st, &[argmax(&logits)], None).unwrap();
    }
    be.profiler(true).unwrap();
    let t = std::time::Instant::now();
    for _ in 0..steps {
        logits = model.forward(&mut st, &[argmax(&logits)], None).unwrap();
    }
    be.profiler(false).unwrap();
    println!("{steps} tokens: {:.2} ms per token", 1000.0 * t.elapsed().as_secs_f64() / steps as f64);
}
