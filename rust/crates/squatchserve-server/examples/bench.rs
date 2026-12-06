//! Speed on any backend this build has: time to first token, prompt reading
//! (2,048 and 8,192 tokens), writing speed after a short and a 2,048-token
//! prompt, memory, and where the time goes.
//!
//!   cargo run --release -p squatchserve-server --features vulkan --example bench -- \
//!       <model_dir> --backend vulkan [--decode 256] [--no-8k] [--runs 3] [--mtp 1,2,3]
//!
//! Each number is the middle of `--runs` runs. Greedy decoding. With
//! `--mtp`, writing speed is also measured with the MTP head drafting 1, 2,
//! ... tokens per step (through the engine's `Generator`), with the share
//! of drafts kept, and the text is checked against plain decoding.

use squatchserve_core::chat::{self, ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Engine, Generator};
use squatchserve_core::sampling::{Sampler, SamplingParams};
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, Model, Timings};
#[allow(unused_imports)]
use squatchserve_core::backend::Backend;
use squatchserve_core::sampling::argmax;
use squatchserve_core::tokenizer::Tokenizer;
use std::time::Instant;

fn prompt_ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let msgs = vec![Value::obj([("role", Value::str("user")), ("content", Value::str(text))])];
    let (segs, _) = chat::encode(&msgs, None, &ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() }).unwrap();
    chat::to_tokens(tok, &segs)
}

/// A user message whose whole prompt is exactly `target` tokens.
fn long_prompt(tok: &Tokenizer, target: usize) -> Vec<u32> {
    let para = "The history of the region is long and complicated. Farmers settled the river valleys first, \
        building small villages of timber and stone, and trading grain, wool and salt with the hill people. \
        Over centuries the villages grew into market towns, linked by roads that followed the old drove paths. ";
    let mut text = String::new();
    while prompt_ids(tok, &text).len() < target + 50 {
        text.push_str(para);
    }
    let mut ids = prompt_ids(tok, &text);
    while ids.len() > target {
        let cut = text.rfind(' ').unwrap_or(0);
        text.truncate(cut);
        ids = prompt_ids(tok, &text);
    }
    while ids.len() < target {
        text.push_str(" x");
        ids = prompt_ids(tok, &text);
    }
    ids
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// GPU memory in use on the machine (amdgpu: VRAM + GTT), in bytes.
fn gpu_used() -> Option<u64> {
    let mut total = 0;
    let mut any = false;
    for f in ["mem_info_vram_used", "mem_info_gtt_used"] {
        if let Ok(s) = std::fs::read_to_string(format!("/sys/class/drm/card0/device/{f}")) {
            total += s.trim().parse::<u64>().ok()?;
            any = true;
        }
    }
    any.then_some(total)
}

/// This process's peak resident memory (VmHWM), in bytes.
fn peak_rss() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
}

/// Prompt reading the way the engine does it (chunks of 2,048).
fn prefill(model: &Model, st: &mut squatchserve_core::model::SeqState, ids: &[u32], tm: Option<&mut Timings>) -> Vec<f32> {
    let mut logits = Vec::new();
    let mut t = Timings::default();
    let want = tm.is_some();
    for chunk in ids.chunks(2048) {
        logits = model.forward(st, chunk, if want { Some(&mut t) } else { None }).unwrap();
    }
    if let Some(acc) = tm {
        acc.add(&t);
    }
    logits
}

struct Run {
    ttft: f64,
    decode_tps: f64,
}

fn once(model: &Model, ids: &[u32], decode: usize) -> Run {
    let be = model.backend.clone();
    let mut st = model.new_state(ids.len() + decode + 1).unwrap();
    be.synchronize().unwrap();
    let t0 = Instant::now();
    let mut logits = prefill(model, &mut st, ids, None);
    let ttft = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    for _ in 0..decode {
        let next = argmax(&logits);
        logits = model.forward(&mut st, &[next], None).unwrap();
    }
    be.synchronize().unwrap();
    let dt = t1.elapsed().as_secs_f64();
    Run { ttft, decode_tps: if decode > 0 { decode as f64 / dt } else { 0.0 } }
}

/// Greedy decoding through the engine's Generator with `drafts` MTP drafts
/// per step (0: plain): time to first token, writing speed, the tokens,
/// drafted and kept drafts. The draft count is used as given, even above
/// what the server allows (`Backend::invariant_rows() - 1`): the text check
/// below shows whether more drafts would still keep greedy text identical.
fn once_gen(engine: &Engine, ids: &[u32], decode: usize, drafts: usize) -> (f64, f64, Vec<u32>, usize, usize) {
    let be = engine.model.backend.clone();
    be.synchronize().unwrap();
    let t0 = Instant::now();
    let mtp = (drafts > 0).then(|| squatchserve_core::spec::MtpOptions { max_drafts: drafts, adaptive: false, sampled: false });
    let mut g = Generator::with_drafting(engine, ids.len() + decode + 16, mtp).unwrap();
    g.prefill(ids, None).unwrap();
    let mut sampler = Sampler::new(SamplingParams::greedy());
    let mut out = vec![g.next(&mut sampler).unwrap()];
    let ttft = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    while out.len() < decode + 1 {
        out.push(g.next(&mut sampler).unwrap());
    }
    be.synchronize().unwrap();
    let dt = t1.elapsed().as_secs_f64();
    (ttft, decode as f64 / dt, out, g.drafted, g.accepted)
}

fn breakdown(name: &str, t: &Timings, total: f64, per: f64) {
    let parts = [
        ("MoE routing + experts (8/token)", t.moe_experts),
        ("Gated DeltaNet (30 layers)", t.deltanet),
        ("sparse attention (10 layers)", t.attention),
        ("hyper-connection mixing", t.hyper),
        ("MoE router (linear)", t.moe_router),
        ("shared expert", t.moe_shared),
        ("n-gram table (PLE)", t.ple),
        ("output layer + logits copy", t.head),
        ("embedding", t.embed),
    ];
    println!("  where the time goes, {name} ({:.1} ms {}; a sync after each part, so parts add up to a little more than the real time):", 1000.0 * total / per, if per > 1.0 { "per token" } else { "total" });
    for (n, v) in parts {
        println!("    {n:<30} {:>8.2} ms  {:>5.1}%", 1000.0 * v / per, 100.0 * v / total);
    }
    let other = (total - t.total()).max(0.0);
    println!("    {:<30} {:>8.2} ms  {:>5.1}%", "other (host side)", 1000.0 * other / per, 100.0 * other / total);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: bench <model_dir> --backend <name> [--decode N] [--runs N] [--no-8k]"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").unwrap_or_else(|| "auto".into());
    let decode: usize = flag("--decode").and_then(|s| s.parse().ok()).unwrap_or(256);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let do_8k = !args.iter().any(|a| a == "--no-8k");
    let weights = flag("--weights").map(|w| squatchserve_core::model::WeightFormat::parse(&w).expect("--weights bf16|fp8|q8|q4")).unwrap_or_default();
    let mtp: Vec<usize> = flag("--mtp").map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect()).unwrap_or_default();

    let gpu0 = gpu_used();
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let t = Instant::now();
    let mut engine = Engine::load(&dir, be.clone(), &LoadOptions { load_mtp: !mtp.is_empty(), weights, ..Default::default() }).unwrap();
    let info = be.info();
    println!("backend {} on {}; weights {}; model loaded in {:.1} s", info.name, info.device, weights.name(), t.elapsed().as_secs_f64());
    if !engine.model.weight_cache.is_empty() {
        println!("  {}", engine.model.weight_cache);
    }
    let gpu_loaded = gpu_used();
    if let (Some(a), Some(b)) = (gpu0, gpu_loaded) {
        println!("memory: GPU (VRAM + GTT, whole machine) {:.1} GB more than before loading, right after loading", (b.saturating_sub(a)) as f64 / 1e9);
    }
    let tok = Tokenizer::from_dir(&dir).unwrap();

    let model = &engine.model;
    // warm-up (shader compilation, allocator)
    once(model, &prompt_ids(&tok, "Hello"), 8);

    let short = prompt_ids(&tok, "Write a short paragraph about why the sky looks blue.");
    let long = long_prompt(&tok, 2048);
    let mem = |when: &str| {
        if let (Some(a), Some(b)) = (gpu0, gpu_used()) {
            println!("memory: GPU (VRAM + GTT, whole machine) {:.1} GB more than before loading, {when}", (b.saturating_sub(a)) as f64 / 1e9);
        }
    };
    let rs: Vec<Run> = (0..runs).map(|_| once(model, &short, decode)).collect();
    println!(
        "short prompt ({} tokens): time to first token {:.3} s; writing {:.1} tokens/s ({decode} tokens)",
        short.len(),
        median(rs.iter().map(|r| r.ttft).collect()),
        median(rs.iter().map(|r| r.decode_tps).collect())
    );
    let rl: Vec<Run> = (0..runs).map(|_| once(model, &long, decode)).collect();
    let t2k = median(rl.iter().map(|r| r.ttft).collect());
    println!(
        "2,048-token prompt: read in {:.2} s ({:.0} tokens/s); writing after it {:.1} tokens/s",
        t2k,
        2048.0 / t2k,
        median(rl.iter().map(|r| r.decode_tps).collect())
    );
    mem("after the 2,048-token prompt");
    if do_8k {
        let l8 = long_prompt(&tok, 8192);
        let r8: Vec<Run> = (0..runs.min(2)).map(|_| once(model, &l8, 0)).collect();
        let t8 = median(r8.iter().map(|r| r.ttft).collect());
        println!("8,192-token prompt: read in {:.2} s ({:.0} tokens/s)", t8, 8192.0 / t8);
        mem("after the 8,192-token prompt");
    }

    // breakdowns
    let mut st = model.new_state(long.len() + 64).unwrap();
    let mut tp = Timings::default();
    let t3 = Instant::now();
    let mut logits = prefill(model, &mut st, &long, Some(&mut tp));
    let pt = t3.elapsed().as_secs_f64();
    let mut td = Timings::default();
    let steps = 32;
    let t4 = Instant::now();
    for _ in 0..steps {
        let next = argmax(&logits);
        logits = model.forward(&mut st, &[next], Some(&mut td)).unwrap();
    }
    let dt = t4.elapsed().as_secs_f64();
    breakdown("writing (after 2,048 tokens)", &td, dt, steps as f64);
    breakdown("reading 2,048 tokens", &tp, pt, 1.0);

    // MTP: writing speed with 1, 2, 3 ... drafts per step (greedy, so the
    // text must equal plain decoding's)
    if !mtp.is_empty() {
        let pairs = [("short prompt", &short), ("2,048-token prompt", &long)];
        let mut plain: Vec<Vec<u32>> = Vec::new();
        for (name, ids) in pairs {
            let r: Vec<_> = (0..runs).map(|_| once_gen(&engine, ids, decode, 0)).collect();
            println!("MTP off, after the {name}: writing {:.1} tokens/s", median(r.iter().map(|x| x.1).collect()));
            plain.push(r[0].2.clone());
        }
        let cap = engine.model.backend.invariant_rows().saturating_sub(1);
        for &d in &mtp {
            if d > cap {
                println!("(MTP {d}: above this backend's limit of {cap}; the server would draft {cap}; measured as asked)");
            }
            for (pi, (name, ids)) in pairs.iter().enumerate() {
                let r: Vec<_> = (0..runs).map(|_| once_gen(&engine, ids, decode, d)).collect();
                let (drafted, kept) = (r[0].3, r[0].4);
                let same = r[0].2 == plain[pi];
                let first_diff = r[0].2.iter().zip(&plain[pi]).position(|(a, b)| a != b);
                println!(
                    "MTP {d} draft(s), after the {name}: writing {:.1} tokens/s; time to first token {:.3} s; {kept}/{drafted} drafts kept ({:.0}%); text {}",
                    median(r.iter().map(|x| x.1).collect()),
                    median(r.iter().map(|x| x.0).collect()),
                    100.0 * kept as f64 / drafted.max(1) as f64,
                    if same { "same as without MTP".to_string() } else { format!("differs from token {}", first_diff.unwrap_or(0)) }
                );
            }
        }
    }

    let gpu1 = gpu_used();
    if let (Some(a), Some(b)) = (gpu0, gpu1) {
        println!("memory: GPU (VRAM + GTT, whole machine) {:.1} GB more than before loading, at the end (with caches)", (b.saturating_sub(a)) as f64 / 1e9);
    }
    if let Some(r) = peak_rss() {
        println!("memory: this process's peak resident memory {:.1} GB (includes mapped checkpoint pages read while loading)", r as f64 / 1e9);
    }
}
