//! Where prompt reading and writing spend their time, op by op, on any
//! backend (through `squatchserve_core::profiler::ProfiledBackend`).
//!
//!   cargo run --release -p squatchserve-server --features rocm,vulkan --example opprofile -- \
//!       <model_dir> --backend rocm [--weights bf16] [--prompt 2048] [--top 40] [--decode 16]
//!
//! First the prompt is read once without timing (the real wall time), then
//! again with a wait after every op (the table).

use squatchserve_core::backend::Backend;
use squatchserve_core::model::{LoadOptions, Model, WeightFormat};
use squatchserve_core::profiler::{ProfileLine, ProfiledBackend};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;
use std::time::Instant;

/// CPU time of this process so far (user + system), from /proc (Linux).
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let tail = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = tail.split_whitespace().collect();
    let tick = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (tick(11) + tick(12)) / 100.0
}

fn show(title: &str, lines: &[ProfileLine], per: f64, top: usize) {
    let total: f64 = lines.iter().map(|l| l.2).sum();
    println!("{title}: {:.1} ms of op time{}", 1e3 * total / per, if per > 1.0 { " per token" } else { "" });
    for (k, n, s) in lines.iter().take(top) {
        println!("  {k:<44} {:>9.2} ms {:>5.1}%  {:>7.1} calls", 1e3 * s / per, 100.0 * s / total, *n as f64 / per);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: opprofile <model_dir> --backend <name>"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").unwrap_or_else(|| "auto".into());
    let weights = flag("--weights").map(|w| WeightFormat::parse(&w).expect("--weights bf16|fp8|q8|q4")).unwrap_or_default();
    let plen: usize = flag("--prompt").and_then(|s| s.parse().ok()).unwrap_or(2048);
    let top: usize = flag("--top").and_then(|s| s.parse().ok()).unwrap_or(40);
    let decode: usize = flag("--decode").and_then(|s| s.parse().ok()).unwrap_or(16);

    let inner = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let prof = Arc::new(ProfiledBackend::new(inner));
    let t = Instant::now();
    let model = Model::load(&dir, prof.clone() as Arc<dyn Backend>, &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    println!("backend {}; weights {}; loaded in {:.1} s {}", prof.name(), weights.name(), t.elapsed().as_secs_f64(), model.weight_cache);

    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let read = |timed: bool| -> (f64, Vec<f32>) {
        let mut st = model.new_state(plen + decode + 8).unwrap();
        prof.enable(timed);
        prof.synchronize().unwrap();
        let t = Instant::now();
        let mut logits = Vec::new();
        for c in ids.chunks(2048) {
            logits = model.forward(&mut st, c, None).unwrap();
        }
        prof.synchronize().unwrap();
        let dt = t.elapsed().as_secs_f64();
        if timed && decode > 0 {
            prof.take();
            let mut l = logits.clone();
            let t = Instant::now();
            for _ in 0..decode {
                l = model.forward(&mut st, &[argmax(&l)], None).unwrap();
            }
            let per = t.elapsed().as_secs_f64() / decode as f64;
            let lines = prof.take();
            show(&format!("writing after {plen} tokens ({:.1} ms per token with a wait after each op)", 1e3 * per), &lines, decode as f64, top);
        }
        prof.enable(false);
        (dt, logits)
    };
    // warm-up, then the real time, then the timed pass
    {
        let mut st = model.new_state(64).unwrap();
        model.forward(&mut st, &ids[..32.min(plen)], None).unwrap();
    }
    // The GPU's clock ramps up over a few seconds of load (and the first
    // full-size read also grows the memory pools): report the best of four.
    let (w1, _) = read(false);
    let mut wall = w1;
    let c0 = cpu_seconds();
    for _ in 0..3 {
        wall = wall.min(read(false).0);
    }
    println!(
        "prompt of {plen} tokens: {:.3} s wall, best of 4 ({:.0} tokens/s; first read {:.3} s; {:.2} s of CPU time per read)",
        wall,
        plen as f64 / wall,
        w1,
        (cpu_seconds() - c0) / 3.0
    );
    let mut st = model.new_state(plen + 8).unwrap();
    prof.enable(true);
    let t = Instant::now();
    for c in ids.chunks(2048) {
        model.forward(&mut st, c, None).unwrap();
    }
    let timed = t.elapsed().as_secs_f64();
    let lines = prof.take();
    prof.enable(false);
    show(&format!("reading {plen} tokens ({timed:.3} s with a wait after each op)"), &lines, 1.0, top);
    if decode > 0 {
        read(true);
    }
}
