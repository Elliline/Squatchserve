//! GPU time per kernel on Vulkan, for writing and for reading a prompt.
//!   SQUATCHSERVE_VK_PROFILE=1 cargo run --release -p squatchserve-vulkan --example profile -- <model_dir> [prompt_tokens]
use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;
use std::time::Instant;

fn show(title: &str, prof: &[(&'static str, u64, f64)], per: f64) {
    let total: f64 = prof.iter().map(|p| p.2).sum();
    println!("{title}: {:.2} ms of GPU time{}", total / per, if per > 1.0 { " per token" } else { "" });
    for (k, n, ms) in prof {
        println!("  {k:<18} {:>8.3} ms {:>5.1}%  {:>7.1} launches", ms / per, 100.0 * ms / total, *n as f64 / per);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let plen: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().unwrap());
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false, weights: std::env::var("SQUATCHSERVE_WEIGHTS").ok().and_then(|w| squatchserve_core::model::WeightFormat::parse(&w)).unwrap_or_default(), ..Default::default() }).unwrap();
    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut st = model.new_state(plen + 80).unwrap();
    // warm-up: the whole prompt once (first-use work such as the matrix-unit
    // weight checks, memory pools, and the GPU clock's ramp)
    for _ in 0..2 {
        let mut w = model.new_state(plen + 8).unwrap();
        for c in ids.chunks(2048) {
            model.forward(&mut w, c, None).unwrap();
        }
    }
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
