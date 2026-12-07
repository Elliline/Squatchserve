//! Where a Vulkan decoding step's time goes: GPU time inside kernels (from
//! timestamps around every dispatch) against the wall clock, and how many
//! dispatches a step records. Run with SQUATCHSERVE_VK_PROFILE=1 for the
//! kernel times (the timestamps add a little time themselves).
//!
//!   SQUATCHSERVE_VK_PROFILE=1 vkgaps <model_dir> [--weights q4] [--rows 1] [--steps 32]

use squatchserve_core::backend::Backend;
use squatchserve_core::model::{LoadOptions, Model, VerifyCkpt, WeightFormat};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: vkgaps <model_dir>"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let weights = flag("--weights").map(|w| WeightFormat::parse(&w).expect("--weights")).unwrap_or_default();
    let rows: usize = flag("--rows").and_then(|s| s.parse().ok()).unwrap_or(1);
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(32);
    let vk = Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("open the GPU"));
    eprintln!("{}", vk.describe());
    let model = Model::load(&dir, vk.clone() as Arc<dyn Backend>, &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    let ids: Vec<u32> = (0..64u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut st = model.new_state(64 + (steps + 8) * rows + 64).unwrap();
    model.forward(&mut st, &ids, None).unwrap();
    let toks: Vec<u32> = (0..rows as u32).map(|i| 2000 + i * 13).collect();
    let step = |st: &mut _| {
        if rows == 1 {
            model.forward(st, &toks, None).unwrap();
        } else {
            let mut ck = VerifyCkpt::default();
            let (am, _) = model.forward_verify(st, &toks, &mut ck).unwrap();
            std::hint::black_box(am);
        }
    };
    for _ in 0..4 {
        step(&mut st);
    }
    vk.synchronize().unwrap();
    let _ = vk.take_profile();
    let l0 = vk.launches();
    let t = Instant::now();
    for _ in 0..steps {
        step(&mut st);
    }
    vk.synchronize().unwrap();
    let wall = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let launches = (vk.launches() - l0) as f64 / steps as f64;
    let prof = vk.take_profile();
    let gpu: f64 = prof.iter().map(|p| p.2).sum::<f64>() / steps as f64;
    println!("# vulkan, weights {}, {rows} row(s) per step", weights.name());
    println!("wall {wall:.2} ms per step, {launches:.0} dispatches per step");
    if gpu > 0.0 {
        println!("inside kernels {gpu:.2} ms ({:.0}%), between them {:.2} ms ({:.1} us per dispatch)", 100.0 * gpu / wall, wall - gpu, 1e3 * (wall - gpu) / launches);
        for (name, n, ms) in prof.iter().take(30) {
            println!("  {name:<22} {:>7.3} ms {:>6.1} calls {:>7.1} us each", ms / steps as f64, *n as f64 / steps as f64, 1e3 * ms / *n as f64);
        }
    }
}
