//! Where one plain decoding step (one generated token, one user) spends its
//! time on ROCm or Vulkan, for speed work only:
//!
//! 1. the real wall time per token (nothing waits inside a step),
//! 2. the model's own per-part clock (`Timings`: a wait after each part;
//!    with the GPU timer on, the GPU time inside each part's kernels),
//! 3. with the backend's GPU timer switched on, time inside each kernel and
//!    the dispatch count; the wall time minus the kernel time is what is
//!    spent between kernels (launch, sync and host work).
//!
//!   decodeparts <model_dir> --backend rocm|vulkan [--weights bf16|q4] [--context 256] [--steps 32]
//!   decodeparts - --backend rocm|vulkan --launch-only   (the cost of one tiny launch)
//!   decodeparts <model_dir> --backend vulkan --checksum  (a fingerprint of every logit
//!       of 48 greedy steps after 1-, 4- and 8-token passes: equal fingerprints
//!       before and after a kernel change mean bit-identical output)
//!
//! The GPU timer: SQUATCHSERVE_ROCM_PROFILE=gpu (HIP events) or
//! SQUATCHSERVE_VK_PROFILE=1 (Vulkan timestamps). Run once without it for
//! the honest wall time, once with it for the kernel table.

use squatchserve_core::backend::{Backend, Binary, Broadcast, HostData};
use squatchserve_core::model::{LoadOptions, Model, Timings, WeightFormat};
use squatchserve_core::sampling::argmax;
use std::sync::Arc;
use std::time::Instant;

/// The concrete backend, for its kernel profile (seconds per kernel name).
enum Be {
    #[cfg(feature = "rocm")]
    Rocm(Arc<squatchserve_rocm::RocmBackend>),
    #[cfg(feature = "vulkan")]
    Vulkan(Arc<squatchserve_vulkan::VulkanBackend>),
}

impl Be {
    fn dyn_be(&self) -> Arc<dyn Backend> {
        match self {
            #[cfg(feature = "rocm")]
            Be::Rocm(b) => b.clone(),
            #[cfg(feature = "vulkan")]
            Be::Vulkan(b) => b.clone(),
        }
    }
    /// (kernel, launches, seconds), largest first.
    fn take(&self) -> Vec<(&'static str, u64, f64)> {
        match self {
            #[cfg(feature = "rocm")]
            Be::Rocm(b) => b.take_profile(),
            // Vulkan reports milliseconds
            #[cfg(feature = "vulkan")]
            Be::Vulkan(b) => b.take_profile().into_iter().map(|(k, n, ms)| (k, n, ms / 1e3)).collect(),
        }
    }
    /// Kernel launches so far, where the backend counts them.
    fn launches(&self) -> Option<u64> {
        match self {
            #[cfg(feature = "rocm")]
            Be::Rocm(_) => None,
            #[cfg(feature = "vulkan")]
            Be::Vulkan(b) => Some(b.launches()),
        }
    }
}

/// CPU time of this process so far (user + system), from /proc (Linux;
/// assumes the usual 100 clock ticks a second).
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let tail = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = tail.split_whitespace().collect();
    let tick = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (tick(11) + tick(12)) / 100.0
}

/// The cost of one tiny launch: 4,096 back-to-back adds of 2,048 values
/// with no wait between them (microseconds per launch, best of 3).
fn tiny_launch_us(be: &dyn Backend) -> f64 {
    let a = be.upload(HostData::Bf16(&vec![0x3f80u16; 2048]), &[1, 2048]).unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        be.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..4096 {
            std::hint::black_box(be.binary(&a, &a, Binary::Add, Broadcast::Same).unwrap());
        }
        be.synchronize().unwrap();
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / 4096.0);
    }
    best
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: decodeparts <model_dir> --backend rocm|vulkan"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").expect("--backend rocm|vulkan");
    let weights = flag("--weights").map(|w| WeightFormat::parse(&w).expect("--weights bf16|fp8|q8|q4")).unwrap_or_default();
    let context: usize = flag("--context").and_then(|s| s.parse().ok()).unwrap_or(256);
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(32).max(1);

    let be = match backend.as_str() {
        #[cfg(feature = "rocm")]
        "rocm" => Be::Rocm(Arc::new(squatchserve_rocm::RocmBackend::new().expect("open the GPU"))),
        #[cfg(feature = "vulkan")]
        "vulkan" => Be::Vulkan(Arc::new(squatchserve_vulkan::VulkanBackend::new().expect("open the GPU"))),
        other => panic!("backend {other}: not rocm or vulkan, or not in this build"),
    };
    let dbe = be.dyn_be();
    if args.iter().any(|a| a == "--launch-only") {
        println!("# {backend}: one tiny launch (2,048-value add, back to back): {:.2} us", tiny_launch_us(dbe.as_ref()));
        return;
    }
    let model = Model::load(&dir, dbe.clone(), &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    println!("# {backend}, weights {}, context {context}, {steps} steps a round", weights.name());

    if args.iter().any(|a| a == "--checksum") {
        let mut st = model.new_state(context + 128).unwrap();
        let ids: Vec<u32> = (0..context as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |l: &[f32]| {
            for v in l {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
            }
        };
        let mut l = Vec::new();
        for c in ids.chunks(512) {
            l = model.forward(&mut st, c, None).unwrap();
        }
        eat(&l);
        // passes of 4 and 8 tokens (the verify sizes), then 1-token steps
        for n in [4usize, 8] {
            let t: Vec<u32> = (0..n as u32).map(|i| 3000 + i * 17).collect();
            let all = model.forward_all_logits(&mut st, &t).unwrap();
            eat(&all);
        }
        let mut toks = Vec::new();
        let mut tok = argmax(&l);
        for _ in 0..48 {
            l = model.forward(&mut st, &[tok], None).unwrap();
            eat(&l);
            tok = argmax(&l);
            toks.push(tok);
        }
        println!("checksum {h:016x}; tokens {toks:?}");
        return;
    }

    // a context of `context` tokens, then greedy decoding from it
    let ids: Vec<u32> = (0..context as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let rounds = 3;
    let mut st = model.new_state(context + (rounds + 3) * steps + 16).unwrap();
    let mut logits = Vec::new();
    for c in ids.chunks(512) {
        logits = model.forward(&mut st, c, None).unwrap();
    }
    let mut tok = argmax(&logits);
    let mut step = |st: &mut _, tm: Option<&mut Timings>| {
        let l = model.forward(st, &[tok], tm).unwrap();
        tok = argmax(&l);
    };
    for _ in 0..8 {
        step(&mut st, None);
    }
    dbe.synchronize().unwrap();
    let _ = be.take();

    // 1. wall time per token, middle of `rounds` rounds
    let l0 = be.launches();
    let mut walls = Vec::new();
    let c0 = cpu_seconds();
    let mut kern: Vec<(&'static str, u64, f64)> = Vec::new();
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..steps {
            step(&mut st, None);
        }
        dbe.synchronize().unwrap();
        walls.push(t.elapsed().as_secs_f64() * 1e3 / steps as f64);
        // the kernel table is read after each round (keeps the event pool small)
        for (k, n, s) in be.take() {
            match kern.iter_mut().find(|e| e.0 == k) {
                Some(e) => {
                    e.1 += n;
                    e.2 += s;
                }
                None => kern.push((k, n, s)),
            }
        }
    }
    let wall = median(walls.clone());
    let per = (rounds * steps) as f64;
    let cpu = (cpu_seconds() - c0) * 1e3 / per;
    println!("wall: {wall:.2} ms per token ({:.1} tokens/s); rounds {:?}", 1e3 / wall, walls.iter().map(|w| format!("{w:.2}")).collect::<Vec<_>>());
    println!("CPU time: {cpu:.2} ms per token ({:.0}% of wall; above ~90% the host can't queue work fast enough)", 100.0 * cpu / wall);

    // whether a GPU timer is on (only the GPU timers report it;
    // SQUATCHSERVE_ROCM_PROFILE=1 does not)
    let gpu_clock = dbe.take_gpu_time().is_some();

    // 3. kernels (only with the backend's GPU timer on)
    if !kern.is_empty() {
        kern.sort_by(|a, b| b.2.total_cmp(&a.2));
        let is_gap = |k: &str| k.starts_with('(');
        let inside: f64 = kern.iter().filter(|e| !is_gap(e.0)).map(|e| e.2).sum::<f64>() * 1e3 / per;
        let launches = match (l0, be.launches()) {
            (Some(a), Some(b)) => (b - a) as f64 / per,
            _ => kern.iter().filter(|e| !is_gap(e.0)).map(|e| e.1).sum::<u64>() as f64 / per,
        };
        println!("kernels: {inside:.2} ms inside kernels per token ({:.0}% of wall), {launches:.0} launches per token", 100.0 * inside / wall);
        if !gpu_clock {
            println!("note: this timer waits after every launch, so the times below include that wait");
        }
        let mean = walls.iter().sum::<f64>() / walls.len() as f64;
        println!("between kernels (mean wall - inside): {:.2} ms ({:.2} us per launch)", mean - inside, 1e3 * (mean - inside) / launches);
        println!("| kernel | ms per token | % of wall | launches per token | us each |");
        for (k, n, s) in &kern {
            let ms = s * 1e3 / per;
            println!("| {k} | {ms:.3} | {:.1} | {:.1} | {:.2} |", 100.0 * ms / wall, *n as f64 / per, 1e6 * s / (*n).max(1) as f64);
        }
    }

    // 2. the model's per-part clock (a wait after each part): wall time per
    // part, or with the GPU timer on, GPU time inside kernels per part
    let mut tm = Timings { gpu_clock, ..Default::default() };
    let t = Instant::now();
    for _ in 0..steps {
        step(&mut st, Some(&mut tm));
    }
    dbe.synchronize().unwrap();
    let timed = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let _ = be.take();
    let f = |s: f64| s * 1e3 / steps as f64;
    let parts = [
        ("embedding", tm.embed),
        ("hyper-connection mixes (hc read/inject)", tm.hyper),
        ("linear attention (DeltaNet)", tm.deltanet),
        ("full attention", tm.attention),
        ("MoE: router + experts + shared expert (one call)", tm.moe_experts + tm.moe_router + tm.moe_shared),
        ("per-layer embeddings", tm.ple),
        ("output head (+ logits to host)", tm.head),
    ];
    let sum = f(tm.total());
    let what = if gpu_clock { "GPU time inside kernels" } else { "wall time, a wait after each part" };
    println!("parts ({what}): {timed:.2} ms per token wall; parts add to {sum:.2}");
    println!("| part | ms per token | % of parts |");
    for (name, s) in parts {
        println!("| {name} | {:.2} | {:.1} |", f(s), 100.0 * f(s) / sum);
    }
}
