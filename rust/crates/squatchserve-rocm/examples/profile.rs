//! GPU time per kernel on ROCm, for reading a prompt and for writing.
//!   SQUATCHSERVE_ROCM_PROFILE=1 cargo run --release -p squatchserve-rocm --example profile -- <model_dir> [prompt_tokens]
//! (SQUATCHSERVE_WEIGHTS picks the weight format.) Waiting after every
//! launch makes the total a little more than the real time.
use squatchserve_core::model::{LoadOptions, Model, WeightFormat};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;
use std::time::Instant;

fn show(title: &str, prof: &[(&'static str, u64, f64)], per: f64) {
    let total: f64 = prof.iter().map(|p| p.2).sum();
    println!("{title}: {:.2} ms of GPU time{}", 1e3 * total / per, if per > 1.0 { " per token" } else { "" });
    for (k, n, s) in prof.iter().take(30) {
        println!("  {k:<22} {:>9.3} ms {:>5.1}%  {:>7.1} launches", 1e3 * s / per, 100.0 * s / total, *n as f64 / per);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let plen: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let be = Arc::new(squatchserve_rocm::RocmBackend::new().unwrap());
    let weights = std::env::var("SQUATCHSERVE_WEIGHTS").ok().and_then(|w| WeightFormat::parse(&w)).unwrap_or_default();
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut st = model.new_state(plen + 80).unwrap();
    let mut w = model.new_state(16).unwrap();
    model.forward(&mut w, &ids[..8], None).unwrap();
    be.take_profile();
    let t = Instant::now();
    let mut logits = Vec::new();
    for c in ids.chunks(2048) {
        logits = model.forward(&mut st, c, None).unwrap();
    }
    println!("prompt of {plen} tokens: {:.2} s wall", t.elapsed().as_secs_f64());
    show("reading the prompt", &be.take_profile(), 1.0);
    let steps = 32;
    let t = Instant::now();
    for _ in 0..steps {
        let next = argmax(&logits);
        logits = model.forward(&mut st, &[next], None).unwrap();
    }
    println!("writing: {:.1} ms per token wall", 1e3 * t.elapsed().as_secs_f64() / steps as f64);
    show("writing", &be.take_profile(), steps as f64);
}
