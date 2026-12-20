//! Full waits for the GPU and wall time per written token at a given
//! context, plain decoding (no drafting).
//!   cargo run --release -p squatchserve-vulkan --example waits -- <model_dir> <context tokens>...
//! SQUATCHSERVE_VK_TOPK=0 for the host's group choice (as before 2026-12-20).
use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: waits <model_dir> <context tokens>...");
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&args[1]);
    let lens: Vec<usize> = args[2..].iter().map(|s| s.parse().ok().filter(|&n: &usize| n > 0).expect("context lengths: whole numbers above 0")).collect();
    let be = Arc::new(squatchserve_vulkan::VulkanBackend::new().unwrap());
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let steps = 48;
    for &plen in &lens {
        let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut st = model.new_state(plen + steps + 8).unwrap();
        let mut logits = Vec::new();
        for c in ids.chunks(2048) {
            logits = model.forward(&mut st, c, None).unwrap();
        }
        // a few tokens first (clocks, pools), then the timed ones
        for _ in 0..8 {
            logits = model.forward(&mut st, &[argmax(&logits)], None).unwrap();
        }
        let (w0, t) = (be.waits(), Instant::now());
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let next = argmax(&logits);
            out.push(next);
            logits = model.forward(&mut st, &[next], None).unwrap();
        }
        let ms = 1e3 * t.elapsed().as_secs_f64() / steps as f64;
        let waits = (be.waits() - w0) as f64 / steps as f64;
        let h = out.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
        println!("context {plen}: {waits:.1} full waits per token, {ms:.2} ms per token ({:.1} tok/s), tokens {h:016x}", 1e3 / ms);
    }
}
