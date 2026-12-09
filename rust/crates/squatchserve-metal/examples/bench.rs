//! Speed and sanity checks for the Metal backend.
//!
//!   cargo run --release -p squatchserve-metal --example bench -- <model dir> <command>
//!
//! Commands:
//!   chat "<message>" [tokens]      greedy reply through the chat format (sanity)
//!   speed [prompt tokens] [tokens] [drafts]
//!                                  time to first token, prompt reading, then
//!                                  writing speed (greedy); drafts > 0 uses MTP
//!                                  (MLX files have no MTP head: set
//!                                  SQUATCHSERVE_MTP_DIR to the FP8 checkpoint)
//!   breakdown [prompt tokens]      where the time goes (synchronized timings)

// The Metal backend exists only on macOS; elsewhere this example is a stub
// (so `cargo build --workspace --all-targets` works on every machine).
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("this example needs macOS (the Metal backend)");
}

#[cfg(target_os = "macos")]
fn main() {
    mac::main()
}

#[cfg(target_os = "macos")]
mod mac {
use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Engine, GenRequest};
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, Timings};
use squatchserve_core::sampling::{argmax, SamplingParams};
use std::sync::Arc;
use std::time::Instant;

unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
}

/// Peak resident memory of this process, in GB.
fn peak_rss_gb() -> f64 {
    let mut u = [0i64; 18];
    // SAFETY: rusage is 18 longs on macOS arm64 (two timevals = 4, then 14 longs).
    unsafe { getrusage(0, &mut u) };
    u[4] as f64 / 1e9 // ru_maxrss, bytes on macOS
}

/// A prompt of exactly `n` tokens: ordinary English prose, repeated.
fn prompt_ids(engine: &Engine, n: usize) -> Vec<u32> {
    let text = "The lighthouse keeper climbed the narrow stairs every evening, counting the steps as his father had taught him. \
        Outside, the sea rolled grey and patient against the rocks, and the gulls argued over scraps on the jetty. \
        He trimmed the wick, polished the great lens, and wrote the weather in the logbook in small careful letters. \
        Ships passed far out on the horizon, their lights moving slowly from east to west like thoughts across a quiet mind. ";
    let mut ids = Vec::new();
    while ids.len() < n {
        ids.extend(engine.tokenizer.encode(text, false));
    }
    ids.truncate(n);
    ids
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench <model dir> chat|speed|breakdown ...");
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&args[1]);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let load_mtp = std::env::var("SQUATCHSERVE_NO_MTP").is_err();
    let t = Instant::now();
    let mtp_dir = std::env::var_os("SQUATCHSERVE_MTP_DIR").map(std::path::PathBuf::from);
    let mut engine = Engine::load(&dir, backend.clone(), &LoadOptions { load_mtp, mtp_dir, ..Default::default() }).expect("load model");
    println!(
        "loaded {} in {:.1} s (MTP head: {}); {:.1} GB of the checkpoint mapped for the GPU",
        dir.display(),
        t.elapsed().as_secs_f64(),
        engine.model.mtp.is_some(),
        backend.mapped_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    );
    engine.mtp_drafts = std::env::var("SQUATCHSERVE_MTP_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let num = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    match args[2].as_str() {
        "chat" => {
            let msg = args.get(3).cloned().unwrap_or_else(|| "Write two sentences about the sea.".into());
            let req = GenRequest {
                messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(&msg))])],
                tools: None,
                chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
                sampling: Some(SamplingParams::greedy()),
                max_tokens: num(4, 64),
                stop: vec![],
            };
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let r = engine.generate(&req, &cancel, &mut |_| {}).expect("generate");
            println!("{}", engine.tokenizer.decode(&r.output_ids));
            println!(
                "{} prompt tokens, first token after {:.2} s, {} tokens at {:.1} tokens/s (MTP drafts: {})",
                r.prompt_tokens,
                r.ttft,
                r.output_ids.len(),
                r.output_ids.len() as f64 / r.decode_seconds,
                engine.mtp_drafts
            );
        }
        "gen" => {
            // bench <dir> gen <chat|code> <temperature> <top_p> <drafts> [tokens] [seeds]
            // writing speed of whole sampled replies through Engine::generate
            // (the server's path), averaged over seeds 1..=seeds
            let kind = args.get(3).map(String::as_str).unwrap_or("chat");
            let msg = match kind {
                "code" => "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
                _ => "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
            };
            let temp: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let top_p: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.95);
            // drafts: N (fixed) or aN (adaptive, up to N)
            let darg = args.get(6).cloned().unwrap_or_else(|| "0".into());
            let adaptive = darg.starts_with('a');
            let drafts: usize = darg.trim_start_matches('a').parse().unwrap_or(0);
            engine.mtp_adaptive = adaptive;
            engine.mtp_adaptive_sampled = adaptive;
            let (max_tokens, seeds) = (num(7, 256), num(8, 3) as u64);
            engine.mtp_drafts = drafts;
            engine.mtp_drafts_sampled = drafts;
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (mut toks, mut secs, mut ttft) = (0usize, 0.0f64, 0.0f64);
            for seed in 0..=seeds {
                let req = GenRequest {
                    messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
                    tools: None,
                    chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
                    sampling: Some(SamplingParams { temperature: temp, top_p, top_k: 20, seed: Some(seed), ..SamplingParams::qwen_thinking() }),
                    max_tokens,
                    stop: vec![],
                };
                let r = engine.generate(&req, &cancel, &mut |_| {}).expect("generate");
                if seed == 0 {
                    continue; // warm-up
                }
                toks += r.output_ids.len();
                secs += r.decode_seconds;
                ttft += r.ttft;
            }
            println!(
                "{kind}, temperature {temp}, top-p {top_p}, top-k 20, drafts {darg}: {toks} tokens over {seeds} replies, {:.1} tokens/s, first token after {:.2} s; peak memory {:.1} GB",
                toks as f64 / secs,
                ttft / seeds as f64,
                peak_rss_gb()
            );
        }
        "speed" => {
            let (np, nt, drafts) = (num(3, 16), num(4, 128), num(5, 0));
            engine.prefill_chunk = 2048;
            let ids = prompt_ids(&engine, np);
            // warm-up (pipelines, first page faults of the weights)
            {
                let mut st = engine.model.new_state(64).unwrap();
                let l = engine.prefill(&mut st, &ids[..ids.len().min(64)], None).unwrap();
                let _ = engine.model.forward(&mut st, &[argmax(&l)], None).unwrap();
            }
            let mut st = engine.model.new_state(np + nt + 8).unwrap();
            if drafts > 0 {
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let t0 = Instant::now();
                let o = squatchserve_core::spec::MtpOptions { max_drafts: drafts, adaptive: false, sampled: false };
                let mut g = squatchserve_core::engine::Generator::with_drafting(&engine, np + nt + 8, Some(o)).expect("MTP needs the head (FP8 dir as SQUATCHSERVE_MTP_DIR for MLX files)");
                g.prefill(&ids, Some(&cancel)).unwrap();
                let mut sampler = squatchserve_core::sampling::Sampler::new(SamplingParams::greedy());
                let first = g.next(&mut sampler).unwrap();
                let ttft = t0.elapsed().as_secs_f64();
                let _ = backend.take_gpu_seconds();
                let t1 = Instant::now();
                let mut out = vec![first];
                while out.len() < nt {
                    out.push(g.next(&mut sampler).unwrap());
                }
                let secs = t1.elapsed().as_secs_f64();
                let gpu = backend.take_gpu_seconds();
                println!("MTP {drafts} drafts: {} of {} drafts accepted ({:.0}%)", g.accepted, g.drafted, 100.0 * g.accepted as f64 / g.drafted.max(1) as f64);
                println!("writing: GPU busy {:.1} ms of {:.1} ms per token", gpu * 1e3 / out.len() as f64, secs * 1e3 / out.len() as f64);
                println!(
                    "prompt {np} tokens: read in {ttft:.2} s ({:.0} tokens/s); wrote {} tokens in {secs:.2} s = {:.1} tokens/s; peak memory {:.1} GB",
                    np as f64 / ttft,
                    out.len(),
                    out.len() as f64 / secs,
                    peak_rss_gb()
                );
                if let Ok(path) = std::env::var("SQUATCHSERVE_SAVE_IDS") {
                    std::fs::write(path, out.iter().take(nt).map(|t| t.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
                }
                println!("peak memory {:.1} GB", peak_rss_gb());
                return;
            }
            let t0 = Instant::now();
            let logits = engine.prefill(&mut st, &ids, None).unwrap();
            let ttft = t0.elapsed().as_secs_f64();
            let _ = backend.take_gpu_seconds();
            let (d0, b0) = (backend.dispatch_count.load(std::sync::atomic::Ordering::Relaxed), backend.barrier_count());
            let t1 = Instant::now();
            let mut id = argmax(&logits);
            let mut out = vec![id];
            for _ in 0..nt {
                let l = engine.model.forward(&mut st, &[id], None).unwrap();
                id = argmax(&l);
                out.push(id);
            }
            let produced = nt;
            if let Ok(path) = std::env::var("SQUATCHSERVE_SAVE_IDS") {
                std::fs::write(path, out.iter().take(nt).map(|t| t.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
            }
            let secs = t1.elapsed().as_secs_f64();
            let gpu = backend.take_gpu_seconds();
            println!("writing: GPU busy {:.1} ms of {:.1} ms per token", gpu * 1e3 / produced as f64, secs * 1e3 / produced as f64);
            let (d1, b1) = (backend.dispatch_count.load(std::sync::atomic::Ordering::Relaxed), backend.barrier_count());
            println!("GPU jobs per token: {:.0}, memory barriers per token: {:.0}", (d1 - d0) as f64 / produced as f64, (b1 - b0) as f64 / produced as f64);
            println!(
                "prompt {np} tokens: read in {ttft:.2} s ({:.0} tokens/s); wrote {produced} tokens in {secs:.2} s = {:.1} tokens/s; peak memory {:.1} GB",
                np as f64 / ttft,
                produced as f64 / secs,
                peak_rss_gb()
            );
            let info = squatchserve_core::backend::Backend::info(backend.as_ref());
            println!("GPU memory in use: {:.1} GB of {:.1} GB", (info.memory_total.unwrap_or(0) - info.memory_free.unwrap_or(0)) as f64 / 1e9, info.memory_total.unwrap_or(0) as f64 / 1e9);
        }
        "trace" => {
            // the GPU jobs of one decoded token, grouped into the steps that
            // memory barriers separate
            let np = num(3, 16);
            let ids = prompt_ids(&engine, np);
            let mut st = engine.model.new_state(np + 8).unwrap();
            let logits = engine.prefill(&mut st, &ids, None).unwrap();
            squatchserve_core::backend::Backend::synchronize(backend.as_ref()).unwrap();
            backend.start_trace();
            let _ = engine.model.forward(&mut st, &[argmax(&logits)], None).unwrap();
            let t = backend.take_trace();
            let mut line = String::new();
            let mut steps = 0;
            for (k, barrier) in &t {
                if *barrier && !line.is_empty() {
                    println!("{line}");
                    line.clear();
                    steps += 1;
                }
                if !line.is_empty() {
                    line.push_str(" | ");
                }
                line.push_str(k);
            }
            println!("{line}");
            println!("{} GPU jobs in {} steps", t.len(), steps + 1);
        }
        "profile" => {
            // per-kernel GPU time (run with SQUATCHSERVE_METAL_PROFILE=1)
            let np = num(3, 2048);
            let ids = prompt_ids(&engine, np);
            let mut st = engine.model.new_state(np + 64).unwrap();
            let logits = engine.prefill(&mut st, &ids, None).unwrap();
            let show = |title: &str, per: usize| {
                let p = backend.take_profile();
                let total: f64 = p.iter().map(|x| x.1).sum();
                println!("{title}: GPU {:.1} ms", total * 1e3 / per as f64);
                for (k, t, c) in p.iter().take(14) {
                    println!("  {k:<18} {:>9.2} ms {:>5.1}%  {:>7} calls", t * 1e3 / per as f64, 100.0 * t / total, c / per as u64);
                }
            };
            show(&format!("prompt {np} tokens"), 1);
            let rows: usize = std::env::var("PROFILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let mut id = argmax(&logits);
            for _ in 0..16 {
                let ids = vec![id; rows];
                let l = engine.model.forward(&mut st, &ids, None).unwrap();
                id = argmax(&l);
            }
            show(&format!("decode, per step of {rows} rows"), 16);
        }
        "accept" => {
            // bench <dir> accept <chat|code> <temperature> <drafts> [tokens] [seeds]:
            // drafts kept per position through MtpDecoder on gen's prompts
            // (greedy at temperature 0, else speculative sampling with top-k 20)
            let kind = args.get(3).map(String::as_str).unwrap_or("chat");
            let msg = match kind {
                "code" => "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
                _ => "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
            };
            let temp: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let darg = args.get(5).cloned().unwrap_or_else(|| "3".into());
            let adaptive = darg.starts_with('a');
            let drafts: usize = darg.trim_start_matches('a').parse::<usize>().unwrap_or(3).clamp(1, squatchserve_core::spec::MAX_DRAFTS);
            let (nt, seeds) = (num(6, 256), num(7, 3) as u64);
            let req = GenRequest {
                messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
                tools: None,
                chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
                sampling: None,
                max_tokens: nt,
                stop: vec![],
            };
            let (ids, _) = engine.prompt_ids(&req).unwrap();
            let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| engine.tokenizer.special_id(t)).collect();
            let mut tot = squatchserve_core::spec::SpecStats::default();
            let mut toks = 0usize;
            for seed in 1..=seeds {
                let sampled = temp > 0.0;
                let o = squatchserve_core::spec::MtpOptions { max_drafts: drafts, adaptive, sampled };
                let mut d = squatchserve_core::spec::MtpDecoder::new(&engine.model, ids.len() + nt + 2 * (drafts + 1) + 16, &o).expect("MTP head");
                let params = SamplingParams { temperature: temp, top_p: 0.95, top_k: 20, seed: Some(seed), ..SamplingParams::qwen_thinking() };
                let mut sampler = squatchserve_core::sampling::Sampler::new(params);
                let mut l = d.read(&ids).unwrap();
                let x = if sampled { sampler.sample(&mut l) } else { argmax(&l) };
                sampler.observe(x);
                let _ = backend.take_profile();
                let ts = Instant::now();
                d.start(x).unwrap();
                let start_s = ts.elapsed().as_secs_f64();
                if std::env::var_os("BENCH_ACCEPT_TIMES").is_some() {
                    for (k, t, c) in backend.take_profile().iter().take(12) {
                        println!("  start: {k:<22} {:>7.2} ms {c:>4} calls", t * 1e3);
                    }
                }
                let tw = Instant::now();
                let mut n = 0;
                'write: while n < nt {
                    let out = if sampled { d.step_sampled(&mut sampler).unwrap() } else { d.step().unwrap() };
                    for &t in &out {
                        sampler.observe(t);
                        n += 1;
                        if stops.contains(&t) {
                            break 'write;
                        }
                    }
                }
                toks += n;
                if std::env::var_os("BENCH_ACCEPT_TIMES").is_some() {
                    let w = tw.elapsed().as_secs_f64();
                    println!("start {:.1} ms; {n} tokens in {:.1} ms ({:.1} tok/s); draft head {:.1} ms, verify/plain {:.1} ms, {} drafting steps", start_s * 1e3, w * 1e3, n as f64 / w, d.stats.draft_s * 1e3, d.stats.verify_s * 1e3, d.stats.steps);
                }
                let s = &d.stats;
                tot.steps += s.steps;
                tot.plain_steps += s.plain_steps;
                tot.resumes += s.resumes;
                tot.drafted += s.drafted;
                tot.accepted += s.accepted;
                for j in 0..squatchserve_core::spec::MAX_DRAFTS {
                    tot.checked_at[j] += s.checked_at[j];
                    tot.kept_at[j] += s.kept_at[j];
                }
                if !sampled {
                    break; // greedy: every seed writes the same text
                }
            }
            let per: Vec<String> = (0..drafts).map(|j| format!("{}/{} = {:.0}%", tot.kept_at[j], tot.checked_at[j], 100.0 * tot.kept_at[j] as f64 / tot.checked_at[j].max(1) as f64)).collect();
            println!(
                "{kind}, temperature {temp}, drafts {darg}: {toks} tokens in {} drafting + {} plain steps, {} catch-ups ({:.2} tokens/step); kept per position (of those checked): {}",
                tot.steps,
                tot.plain_steps,
                tot.resumes,
                toks as f64 / (tot.steps + tot.plain_steps).max(1) as f64,
                per.join(", ")
            );
        }
        "mtpcatch" => {
            // bench <dir> mtpcatch [rows...]: wall and GPU time of the draft
            // head catching up on n rows (warm, repeated), and of one draft
            let model = &engine.model;
            let ids = prompt_ids(&engine, 512);
            let mut st = model.new_state(1024).unwrap();
            let (_, hs) = model.forward_hidden(&mut st, &ids, None).unwrap();
            let mut ms = model.new_mtp_state(1024).unwrap();
            let sizes: Vec<usize> = if args.len() > 3 { args[3..].iter().filter_map(|a| a.parse().ok()).collect() } else { vec![1, 4, 8, 16, 32, 64, 128] };
            for n in sizes {
                use squatchserve_core::backend::Backend as _;
                let h = backend.empty(hs.dtype, &[n, hs.cols()]).unwrap();
                backend.copy_rows(&h, 0, &hs, 0, n).unwrap();
                let tk = &ids[1..=n];
                let mut times = vec![];
                for _ in 0..7 {
                    let _ = backend.take_gpu_seconds();
                    let t = Instant::now();
                    let _ = model.mtp_step_last(&mut ms, &h, tk, 0).unwrap();
                    backend.synchronize().unwrap();
                    times.push((t.elapsed().as_secs_f64(), backend.take_gpu_seconds()));
                }
                times.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (w, g) = times[3];
                println!("draft head over {n:>4} rows: {:.2} ms wall, {:.2} ms GPU busy ({:.3} ms a row)", w * 1e3, g * 1e3, w * 1e3 / n as f64);
            }
        }
        "mtpprof" => {
            // bench <dir> mtpprof [prompt tokens] [tokens] [drafts]: greedy
            // drafting through MtpDecoder, with the time in the draft head
            // and in verify steps (and per-kernel GPU time when run with
            // SQUATCHSERVE_METAL_PROFILE=1)
            let (np, nt, drafts) = (num(3, 16), num(4, 256), num(5, 1));
            let ids = prompt_ids(&engine, np);
            let o = squatchserve_core::spec::MtpOptions { max_drafts: drafts, adaptive: false, sampled: false };
            let mut d = squatchserve_core::spec::MtpDecoder::new(&engine.model, np + nt + 2 * (drafts + 1) + 16, &o).expect("MTP head");
            let l = d.read(&ids).unwrap();
            let _ = backend.take_profile();
            let ts = Instant::now();
            d.start(argmax(&l)).unwrap();
            let start_s = ts.elapsed().as_secs_f64();
            let sp = backend.take_profile();
            println!("start (draft head over the prompt's last chunk): {:.2} ms", start_s * 1e3);
            for (k, t, c) in sp.iter().take(8) {
                println!("  start: {k:<22} {:>7.2} ms {c:>4} calls", t * 1e3);
            }
            let _ = d.step().unwrap(); // warm-up
            let _ = backend.take_profile();
            let _ = backend.take_gpu_seconds();
            let s0 = d.stats.clone();
            let t = Instant::now();
            let mut n = 0;
            while n < nt {
                n += d.step().unwrap().len();
            }
            let secs = t.elapsed().as_secs_f64();
            let gpu = backend.take_gpu_seconds();
            let steps = (d.stats.steps - s0.steps) as f64;
            println!(
                "{drafts} drafts: {n} tokens in {:.0} steps, {:.2} tokens/step, {:.1} tokens/s; per step: {:.2} ms wall, GPU busy {:.2} ms, draft head {:.2} ms, verify {:.2} ms",
                steps,
                n as f64 / steps,
                n as f64 / secs,
                secs * 1e3 / steps,
                gpu * 1e3 / steps,
                (d.stats.draft_s - s0.draft_s) * 1e3 / steps,
                (d.stats.verify_s - s0.verify_s) * 1e3 / steps
            );
            let p = backend.take_profile();
            let total: f64 = p.iter().map(|x| x.1).sum();
            if total > 0.0 {
                println!("per step, profiled: GPU {:.2} ms", total * 1e3 / steps);
                for (k, t, c) in p.iter().take(16) {
                    println!("  {k:<18} {:>9.2} ms {:>5.1}%  {:>7.1} calls", t * 1e3 / steps, 100.0 * t / total, *c as f64 / steps);
                }
            }
        }
        "breakdown" => {
            // Device busy time per part (each part synchronized, so the
            // gaps between parts aren't counted), then the real unsynchronized
            // per-token time to show the gaps between GPU jobs.
            let np = num(3, 2048);
            let ids = prompt_ids(&engine, np);
            let mut st = engine.model.new_state(np + 200).unwrap();
            let mut tm = Timings { gpu_clock: true, ..Default::default() };
            let t0 = Instant::now();
            let logits = engine.prefill(&mut st, &ids, Some(&mut tm)).unwrap();
            println!("prompt {np} tokens: {:.2} s (synchronized); GPU busy per part:", t0.elapsed().as_secs_f64());
            print_timings(&tm, 1);
            let mut id = argmax(&logits);
            let n = 64;
            // real decoding first (no synchronization inside a token)
            let _ = backend.take_gpu_seconds();
            let t0 = Instant::now();
            for _ in 0..n {
                let l = engine.model.forward(&mut st, &[id], None).unwrap();
                id = argmax(&l);
            }
            let wall = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
            let busy = backend.take_gpu_seconds() * 1e3 / n as f64;
            let mut tm = Timings { gpu_clock: true, ..Default::default() };
            for _ in 0..n {
                let l = engine.model.forward(&mut st, &[id], Some(&mut tm)).unwrap();
                id = argmax(&l);
            }
            println!("decode, per token: {wall:.2} ms wall, GPU busy {busy:.2} ms, so {:.2} ms between GPU jobs and on the host", wall - busy);
            println!("GPU busy per part, synchronized after each part ({:.2} ms in all):", tm.total() * 1e3 / n as f64);
            print_timings(&tm, n);
        }
        other => eprintln!("unknown command {other}"),
    }
    println!("peak memory {:.1} GB", peak_rss_gb());
}

fn print_timings(t: &Timings, per: usize) {
    let total = t.total();
    let parts = [
        ("embedding", t.embed),
        ("n-gram (PLE)", t.ple),
        ("hyper-connections", t.hyper),
        ("DeltaNet layers", t.deltanet),
        ("attention layers", t.attention),
        ("MoE router", t.moe_router),
        ("MoE experts", t.moe_experts),
        ("MoE shared expert", t.moe_shared),
        ("output head", t.head),
    ];
    for (name, v) in parts {
        println!("  {name:<20} {:>8.2} ms  {:>5.1}%", v * 1e3 / per as f64, 100.0 * v / total.max(1e-12));
    }
}
}
