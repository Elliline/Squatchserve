//! What checking k tokens in one pass costs next to writing one: wall time
//! of `Model::forward_verify` with k = 1..8 rows (then rolled back to one
//! kept row, as a fully rejected draft does) after a prompt, and optionally
//! where the time goes, op by op.
//!
//!   verifycost <model_dir> --backend rocm|vulkan [--weights q4] [--prompt 512] [--reps 20] [--profile 1,4]

use squatchserve_core::backend::Backend;
use squatchserve_core::model::{LoadOptions, Model, VerifyCkpt, WeightFormat};
use squatchserve_core::profiler::{ProfileLine, ProfiledBackend};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: verifycost <model_dir> --backend <name>"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").unwrap_or_else(|| "auto".into());
    let weights = flag("--weights").map(|w| WeightFormat::parse(&w).expect("--weights")).unwrap_or_default();
    let plen: usize = flag("--prompt").and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = flag("--reps").and_then(|s| s.parse().ok()).unwrap_or(20);
    let profile: Vec<usize> = flag("--profile").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_default();
    let ks: Vec<usize> = flag("--ks").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or((1..=8).collect());

    let inner = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let prof = Arc::new(ProfiledBackend::new(inner));
    let model = Model::load(&dir, prof.clone() as Arc<dyn Backend>, &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    println!("# {backend}, weights {}, prompt {plen}, invariant_rows {}", weights.name(), prof.invariant_rows());
    let ids: Vec<u32> = (0..plen as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut st = model.new_state(plen + 16 * (reps + 4) * 2 + 64).unwrap();
    model.forward(&mut st, &ids, None).unwrap();
    let toks: Vec<u32> = (0..8u32).map(|i| 2000 + i * 13).collect();
    let mut base = 0.0;
    for &k in &ks {
        let run = |n: usize, st: &mut _| -> f64 {
            let t = Instant::now();
            for _ in 0..n {
                let mut ck = VerifyCkpt::default();
                let (am, _) = model.forward_verify(st, &toks[..k], &mut ck).unwrap();
                std::hint::black_box(am);
                model.rollback(st, &ck, 1).unwrap();
            }
            prof.synchronize().unwrap();
            t.elapsed().as_secs_f64() / n as f64
        };
        run(3, &mut st);
        let mut v: Vec<f64> = (0..3).map(|_| run(reps, &mut st)).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        let ms = 1e3 * v[1];
        if k == 1 {
            base = ms;
        }
        println!("verify {k} row(s) + rollback: {ms:.2} ms ({:.2}x one row)", ms / base);
        if profile.contains(&k) {
            prof.enable(true);
            run(reps, &mut st);
            let lines: Vec<ProfileLine> = prof.take();
            prof.enable(false);
            let total: f64 = lines.iter().map(|l| l.2).sum();
            println!("  ops, {k} row(s): {:.2} ms per pass with a wait after each op", 1e3 * total / reps as f64);
            for (name, n, s) in lines.iter().take(25) {
                println!("    {name:<44} {:>8.3} ms {:>5.1}%  {:>6.1} calls", 1e3 * s / reps as f64, 100.0 * s / total, *n as f64 / reps as f64);
            }
        }
    }
}
