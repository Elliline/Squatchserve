//! Writing speed with plain decoding, MTP drafting and the DFlash2 block
//! drafter on any backend this build has, plus N-user totals
//! (`--users 8 [--users-modes plain,b8] [--users-tokens 256]`: N requests at
//! once through the scheduler, each read on its own thread; it fails if any
//! reply is cut off, short, or differs from the same request alone; the
//! same test as crates/squatchserve-cuda/examples/dflash2.rs).
//!
//!   cargo run --release -p squatchserve-server --features rocm,vulkan --example dflash2 -- \
//!       <model_dir> <drafter_dir> [--backend auto|rocm|vulkan|...]
//!       [--modes plain,mtp1,mtp3,b3,b4,b6,b8,auto] [--kinds chat,prose,code] [--tokens 512]
//!       [--runs 3] [--cool 40] [--taps mix] [--configs v0:c0] [--profile]
//!
//! Every cell is the middle of `--runs` runs, each after `--cool` seconds
//! of rest, with the chip temperature (amdgpu hwmon, or nvidia-smi) before
//! each run. Greedy, thinking off, after a warm-up. Speed is tokens after
//! the first over the time after the first (`decode_seconds`), so prompt
//! reading isn't counted. Drafted text is checked against plain greedy text
//! token for token. A mode the engine would cap (a block or draft count the
//! backend can't check row-invariantly) is refused, not quietly run
//! smaller. `--configs vN:cX,...` runs each block mode with the drafter's
//! head cut to N ids (+ the last 384; v0 = the whole head) and confidence
//! cutoff X (c0 = always the whole block); unset: the drafter as loaded
//! (the engine defaults, or SQUATCHSERVE_DFLASH2_VOCAB / _CUTOFF).

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::dflash::DFlash2;
use squatchserve_core::engine::{DrafterKind, Engine, Event, FinishReason, GenRequest, Scheduler, SchedulerConfig};
use std::sync::Arc;
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, TapKind};
use squatchserve_core::sampling::SamplingParams;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const CODE: &str = "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.";
const CHAT: &str = "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.";
const PROSE: &str = "Write a 400-word short story about a lighthouse keeper who finds a message in a bottle.";

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn list(s: &str) -> Vec<String> {
    s.split(',').map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect()
}

fn req(msg: &str, max_tokens: usize) -> GenRequest {
    GenRequest {
        messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
        tools: None,
        chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
        sampling: Some(SamplingParams::greedy()),
        max_tokens,
        stop: vec![],
    }
}

/// The chip temperature in °C: the amdgpu sensor (hwmon), else nvidia-smi.
fn gpu_temp() -> String {
    if let Ok(rd) = std::fs::read_dir("/sys/class/hwmon") {
        for d in rd.flatten() {
            let p = d.path();
            if std::fs::read_to_string(p.join("name")).is_ok_and(|n| n.trim() == "amdgpu") {
                if let Some(t) = std::fs::read_to_string(p.join("temp1_input")).ok().and_then(|s| s.trim().parse::<f64>().ok()) {
                    return format!("{:.0}", t / 1000.0);
                }
            }
        }
    }
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "?".into())
}

/// Set the engine to a mode: plain, auto (per request: DFlash2 at the
/// default block for code-looking requests, else MTP with 1 draft, the
/// engine's default on Vulkan and ROCm with a GGUF file), mtpN (N MTP
/// drafts) or bN (DFlash2, block N).
fn set_mode(engine: &mut Engine, mode: &str) {
    if mode == "plain" {
        engine.drafter = DrafterKind::Off;
    } else if mode == "auto" {
        engine.drafter = DrafterKind::Auto;
        engine.mtp_drafts = 1;
        engine.mtp_adaptive = false;
        engine.dflash_drafts = squatchserve_core::engine::dflash2_default_block(engine.model.backend.name()) - 1;
    } else if let Some(n) = mode.strip_prefix("mtp") {
        engine.drafter = DrafterKind::Mtp;
        engine.mtp_drafts = n.parse().expect("mtpN");
        engine.mtp_adaptive = false;
    } else if let Some(b) = mode.strip_prefix('b') {
        engine.drafter = DrafterKind::DFlash2;
        engine.dflash_drafts = b.parse::<usize>().ok().and_then(|b| b.checked_sub(1)).expect("mode bN needs N of 1 or more");
    } else {
        panic!("mode {mode:?}: plain, auto, mtpN or bN");
    }
}

struct Cell {
    speed: f64,
    temps: Vec<String>,
    kept: usize,
    drafted: usize,
    steps: usize,
    same: bool,
    tokens: usize,
}

fn cell(engine: &mut Engine, mode: &str, msg: &str, tokens: usize, runs: usize, cool: u64, plain: &mut Option<Vec<u32>>) -> Option<Cell> {
    set_mode(engine, mode);
    let p = SamplingParams::greedy();
    let want = if mode == "plain" { None } else { engine.drafts_for(&p).map(|o| o.max_drafts) };
    let k = match mode {
        "plain" => 0,
        // auto drafts per request; outside one it reports MTP's 1 draft
        "auto" => 1,
        m if m.starts_with("mtp") => m[3..].parse().unwrap(),
        m => m[1..].parse::<usize>().unwrap().saturating_sub(1),
    };
    if mode != "plain" && mode != "auto" && want != Some(k) {
        println!("{mode}: refused by the engine (would draft {want:?})");
        return None;
    }
    let cancel = AtomicBool::new(false);
    let mut c = Cell { speed: 0.0, temps: Vec::new(), kept: 0, drafted: 0, steps: 0, same: true, tokens: 0 };
    let mut speeds = Vec::new();
    for _ in 0..runs {
        std::thread::sleep(std::time::Duration::from_secs(cool));
        c.temps.push(gpu_temp());
        let out = engine.generate(&req(msg, tokens), &cancel, &mut |_| {}).unwrap();
        speeds.push(out.output_ids.len().saturating_sub(1) as f64 / out.decode_seconds);
        c.kept += out.accepted;
        c.drafted += out.drafted;
        c.steps += out.draft_steps;
        c.tokens = out.output_ids.len();
        match plain {
            None if mode == "plain" => *plain = Some(out.output_ids.clone()),
            Some(pt) if *pt != out.output_ids => c.same = false,
            _ => {}
        }
    }
    c.speed = median(speeds);
    Some(c)
}

/// The 8-user prompts: distinct long answers (as `serve.rs` "essays":
/// different experts per user, no early stops).
fn user_reqs(n: usize, tokens: usize) -> Vec<GenRequest> {
    const TOPICS: [&str; 8] = ["the history of lighthouses", "how bees make honey", "the water cycle", "building a stone bridge", "the life of a glacier", "how a violin is made", "the first railways", "coral reefs"];
    (0..n).map(|i| req(&format!("Write a long, detailed essay about {}. Use at least 800 words.", TOPICS[i % TOPICS.len()]), tokens)).collect()
}

/// One run of `reqs` at once through the scheduler, each reply read on its
/// own thread. Total tokens per second, or what went wrong for which user.
/// `one_by_one` reads the replies one after another on this thread instead
/// (the 2026-12-14 bug, kept to show the checks catch it; it only shows
/// when a reply is longer than its 256-message channel: 256 tokens showed
/// it on Sparky, well over 256 (e.g. 300) is sure to).
fn users(engine: &Arc<Engine>, reqs: &[GenRequest], alone: &[Vec<u32>], one_by_one: bool) -> Result<(f64, usize), String> {
    let sched = Scheduler::start(engine.clone(), SchedulerConfig { max_queue: 32, max_batch: reqs.len().min(8) });
    let t = Instant::now();
    let subs: Vec<_> = reqs.iter().map(|r| sched.submit(r.clone()).map_err(|e| format!("submit: {e:?}"))).collect::<Result<_, _>>()?;
    let read = |s: squatchserve_core::engine::Submission| -> Result<squatchserve_core::engine::GenResult, String> {
        let mut pieces = 0;
        for e in s.events.iter() {
            match e {
                // the engine marks a reply whose text it had to drop
                Event::Done(_) if s.cancel.load(std::sync::atomic::Ordering::Relaxed) => {
                    return Err(format!("some of its text was dropped (the engine gave up waiting for this reader), after {pieces} pieces of text"))
                }
                Event::Done(r) => return Ok(r),
                Event::Error(e) => return Err(format!("error after {pieces} pieces of text: {}", e.message)),
                Event::Text { .. } => pieces += 1,
                _ => {}
            }
        }
        Err(format!("cut off: no result arrived, after {pieces} pieces of text (about one a token)"))
    };
    let results: Vec<_> = if one_by_one {
        subs.into_iter().map(read).collect()
    } else {
        // one reader per user, all reading at once
        let readers: Vec<_> = subs.into_iter().map(|s| std::thread::spawn(move || read(s))).collect();
        readers.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("reader thread panicked".into()))).collect()
    };
    let secs = t.elapsed().as_secs_f64();
    sched.shutdown();
    let mut total = 0;
    let mut bad = Vec::new();
    for (i, r) in results.iter().enumerate() {
        let want = reqs[i].max_tokens;
        match r {
            Err(e) => bad.push(format!("user {}: {e}; asked for {want} tokens", i + 1)),
            Ok(r) => {
                let got = r.output_ids.len();
                total += got;
                if r.finish == FinishReason::Cancelled {
                    bad.push(format!("user {}: cancelled after {got} of {want} tokens", i + 1));
                } else if got != want {
                    bad.push(format!("user {}: {got} tokens instead of {want} ({:?})", i + 1, r.finish));
                } else if r.output_ids != alone[i] {
                    let same = r.output_ids.iter().zip(&alone[i]).take_while(|(a, b)| a == b).count();
                    bad.push(format!("user {}: differs from the same request run alone at token {same}", i + 1));
                }
            }
        }
    }
    if bad.is_empty() {
        Ok((total as f64 / secs, total))
    } else {
        Err(bad.join("; "))
    }
}

/// Where a drafting step's time goes: per block size, the drafter and the
/// check per step (and the drafter's parts with
/// SQUATCHSERVE_DFLASH2_PROFILE=1), and what a check of n rows costs.
fn profile(engine: &Engine, tokens: usize) {
    use squatchserve_core::dflash::{greedy_dflash, take_profile};
    use squatchserve_core::model::VerifyCkpt;
    let dr = engine.dflash.as_ref().unwrap();
    let m = &engine.model;
    for (kind, msg) in [("chat", CHAT), ("code", CODE)] {
        let ids = engine.prompt_ids(&req(msg, tokens)).unwrap().0;
        let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| engine.tokenizer.special_id(s)).collect();
        let t = Instant::now();
        let (plain, _) = squatchserve_core::spec::greedy(m, &ids, tokens, &stop).unwrap();
        println!("{kind}: plain {} tokens, {:.1} ms a token (incl. prompt)", plain.len(), 1000.0 * t.elapsed().as_secs_f64() / plain.len() as f64);
        let (_, st) = squatchserve_core::spec::greedy_mtp(m, &ids, tokens, 1, &stop).unwrap();
        println!(
            "{kind}: mtp1 {} steps, {:.2} tokens a step, draft {:.1} ms + check {:.1} ms a step",
            st.steps,
            1.0 + st.accepted as f64 / st.steps.max(1) as f64,
            1000.0 * st.draft_s / st.steps.max(1) as f64,
            1000.0 * st.verify_s / st.steps.max(1) as f64
        );
        // only the blocks this backend checks row-invariantly (the decoder refuses others)
        for b in [2usize, 3, 4, 6, 8].into_iter().filter(|&b| b <= m.backend.invariant_rows() && b <= dr.cfg.block_size) {
            let _ = take_profile();
            let (out, st) = greedy_dflash(m, dr, &ids, tokens, b - 1, &stop).unwrap();
            let (p, n) = take_profile();
            println!(
                "{kind}: b{b} {} steps, {:.2} tokens a step, draft {:.1} ms + check {:.1} ms a step; same as plain: {}; parts (ms a pass, {n} passes): context {:.2} layers {:.2} head {:.2} copy {:.2} top-k {:.2}",
                st.steps,
                1.0 + st.accepted as f64 / st.steps.max(1) as f64,
                1000.0 * st.draft_s / st.steps.max(1) as f64,
                1000.0 * st.verify_s / st.steps.max(1) as f64,
                out == plain,
                p[0], p[1], p[2], p[3], p[4]
            );
        }
        // a check of n rows, right after the prompt (then undone)
        let mut st = m.new_state(ids.len() + 128).unwrap();
        m.forward(&mut st, &ids, None).unwrap();
        let mut line = format!("{kind}: check of n rows (ms):");
        for n in 1..=8usize {
            let batch = vec![ids[ids.len() - 1]; n];
            let mut v = Vec::new();
            for _ in 0..7 {
                let mut ck = VerifyCkpt::default();
                let t = Instant::now();
                m.forward_verify(&mut st, &batch, &mut ck).unwrap();
                m.backend.synchronize().unwrap();
                v.push(t.elapsed().as_secs_f64() * 1000.0);
                // keep one row: the state moves on a token (fine for timing)
                m.rollback(&mut st, &ck, 1).unwrap();
            }
            line += &format!(" {n}:{:.1}", median(v));
        }
        println!("{line}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: dflash2 <model_dir> <drafter_dir> ..."));
    let ddir = std::path::PathBuf::from(args.get(2).expect("usage: dflash2 <model_dir> <drafter_dir> ..."));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let modes = list(&flag("--modes").unwrap_or("plain,mtp1,mtp3,b3,b4,b6,b8".into()));
    let kinds = list(&flag("--kinds").unwrap_or("chat,code".into()));
    // checked before the model loads (--profile and --taps always use chat and code)
    if let Some(k) = kinds.iter().find(|k| !["chat", "prose", "code"].contains(&k.as_str())) {
        panic!("--kinds: unknown kind {k:?} (chat, prose or code)");
    }
    let tokens: usize = flag("--tokens").and_then(|s| s.parse().ok()).unwrap_or(512);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let cool: u64 = flag("--cool").and_then(|s| s.parse().ok()).unwrap_or(40);
    let taps = list(&flag("--taps").unwrap_or("mix".into()));
    // drafter settings to compare: "vVOCAB:cCUTOFF" each (v0 = whole head, c0 = no cutoff)
    let configs = list(&flag("--configs").unwrap_or("-".into()));

    let backend = flag("--backend").unwrap_or("auto".into());
    let n_users: usize = flag("--users").and_then(|s| s.parse().ok()).unwrap_or(0);
    let users_modes = list(&flag("--users-modes").unwrap_or("plain".into()));
    let one_by_one = args.iter().any(|a| a == "--users-read-one-by-one");
    let users_tokens: usize = flag("--users-tokens").and_then(|s| s.parse().ok()).unwrap_or(256);
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    if be.name() == "cpu" && backend != "cpu" {
        panic!("no GPU backend started (this build has: {}); use --backend cpu to measure on the CPU", squatchserve_server::backends::compiled().join(", "));
    }
    let name = be.name();
    let t = Instant::now();
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    println!("# {name} ({}), loaded in {:.1} s; invariant_rows {}; chip {} C", engine.model.backend.info().device, t.elapsed().as_secs_f64(), engine.model.backend.invariant_rows(), gpu_temp());
    let tap_of = |s: &str| match s {
        "mix" => TapKind::NextMix,
        "mean" => TapKind::StreamMean,
        o => panic!("tap {o:?}: mix or mean"),
    };
    // warm-up
    let cancel = AtomicBool::new(false);
    engine.dflash = Some(DFlash2::load(&ddir, &engine.model, tap_of(&taps[0])).unwrap());
    for m in ["plain", "mtp1", "b4"] {
        set_mode(&mut engine, m);
        let _ = engine.generate(&req(CODE, 32), &cancel, &mut |_| {}).unwrap();
    }

    if args.iter().any(|a| a == "--profile") {
        profile(&engine, tokens);
        return;
    }

    // which target tensor the drafter reads: the one it keeps more drafts with
    if taps.len() > 1 {
        let mut best = (0.0f64, taps[0].clone());
        for tp in &taps {
            engine.dflash = Some(DFlash2::load(&ddir, &engine.model, tap_of(tp)).unwrap());
            let mut line = format!("tap {tp}:");
            let mut tot = 0.0;
            for (kind, msg) in [("chat", CHAT), ("code", CODE)] {
                set_mode(&mut engine, "b8");
                let out = engine.generate(&req(msg, 256), &cancel, &mut |_| {}).unwrap();
                let steps = out.draft_steps.max(1);
                let per = 1.0 + out.accepted as f64 / steps as f64;
                tot += per;
                line += &format!(" {kind} {per:.2} tokens a step ({}/{} kept);", out.accepted, out.drafted);
            }
            println!("{line}");
            if tot > best.0 {
                best = (tot, tp.clone());
            }
        }
        println!("using tap {}", best.1);
        engine.dflash = Some(DFlash2::load(&ddir, &engine.model, tap_of(&best.1)).unwrap());
    }

    // the drafter's settings as loaded (head: ids kept before the last 384; 0 = whole head)
    let loaded = {
        let dr = engine.dflash.as_ref().unwrap();
        (dr.cutoff, if dr.head_vocab() == dr.cfg.vocab { 0 } else { dr.head_vocab() - 384 })
    };
    println!("drafter as loaded: cutoff {}, head {}", loaded.0, if loaded.1 == 0 { "whole".to_string() } else { format!("{} + 384 ids", loaded.1) });
    println!("| kind | mode | setting | tok/s | tokens a step | drafts kept | chip C before runs | same as plain |");
    println!("|---|---|---|---|---|---|---|---|");
    for kind in &kinds {
        let msg = match kind.as_str() {
            "code" => CODE,
            "chat" => CHAT,
            "prose" => PROSE,
            k => panic!("--kinds: unknown kind {k:?} (chat, prose or code)"),
        };
        let mut plain = None;
        let runs_of: Vec<(String, String)> = modes
            .iter()
            .flat_map(|m| if m.starts_with('b') { configs.iter().map(|c| (m.clone(), c.clone())).collect::<Vec<_>>() } else { vec![(m.clone(), "".into())] })
            .collect();
        for (mode, conf) in &runs_of {
            if conf == "-" {
                // the drafter as loaded
                let mut dr = engine.dflash.take().unwrap();
                dr.cutoff = loaded.0;
                dr.set_head_vocab(&engine.model, loaded.1).unwrap();
                engine.dflash = Some(dr);
            } else if !conf.is_empty() {
                let (v, c) = conf.split_once(':').expect("--configs vN:cX");
                let dr = engine.dflash.as_mut().unwrap();
                dr.cutoff = c.trim_start_matches('c').parse().expect("cutoff");
                let v: usize = v.trim_start_matches('v').parse().expect("vocab");
                let mut dr = engine.dflash.take().unwrap();
                dr.set_head_vocab(&engine.model, v).unwrap();
                if v > 0 && dr.head_vocab() == dr.cfg.vocab {
                    println!("(v{v}: the head can't be cut here; whole head used)");
                }
                engine.dflash = Some(dr);
            }
            let Some(c) = cell(&mut engine, mode, msg, tokens, runs, cool, &mut plain) else { continue };
            let per = if c.steps > 0 { format!("{:.2}", 1.0 + c.kept as f64 / c.steps as f64) } else { "-".into() };
            let kept = if c.drafted > 0 { format!("{}/{} ({:.0}%)", c.kept, c.drafted, 100.0 * c.kept as f64 / c.drafted as f64) } else { "-".into() };
            let same = if mode == "plain" || plain.is_none() { "-" } else if c.same { "yes" } else { "NO" };
            let conf = match conf.as_str() { "" => "-", "-" => "as loaded", c => c };
            println!("| {kind} | {mode} | {conf} | {:.1} | {per} | {kept} | {} | {same} |  ({} tokens)", c.speed, c.temps.join(", "), c.tokens);
        }
    }
    if n_users > 0 {
        // a batch is at most 8, and every user gets a different essay
        if n_users > 8 || users_tokens == 0 {
            eprintln!("--users must be 1-8 and --users-tokens at least 1");
            std::process::exit(2);
        }
        let mut engine = engine;
        let reqs = user_reqs(n_users, users_tokens);
        // each request alone, plain greedy: what every reply must match
        set_mode(&mut engine, "plain");
        let never = AtomicBool::new(false);
        let alone: Vec<Vec<u32>> = reqs.iter().map(|r| engine.generate(r, &never, &mut |_| {}).expect("request alone").output_ids).collect();
        for (i, a) in alone.iter().enumerate() {
            if a.len() < users_tokens {
                eprintln!("FAIL: user {}'s prompt stops by itself after {} of {users_tokens} tokens, so it can't test full-length replies", i + 1, a.len());
                std::process::exit(1);
            }
        }
        // Halo's backends aren't batch-invariant: the scheduler then runs
        // one request at a time (the total is one stream's speed, queued)
        println!("(batch-invariant backend: {}; requests run {})", engine.model.backend.batch_invariant(), if engine.model.backend.batch_invariant() { "together" } else { "one at a time" });
        for m in &users_modes {
            set_mode(&mut engine, m);
            // a mode the engine would cap is refused, as in the single-user cells
            if m != "plain" && m != "auto" {
                let want = engine.drafts_for(&SamplingParams::greedy()).map(|o| o.max_drafts);
                let k = if let Some(d) = m.strip_prefix("mtp") { d.parse().unwrap_or(0) } else { m[1..].parse::<usize>().unwrap_or(1).saturating_sub(1) };
                if want != Some(k) {
                    println!("{n_users} users, {m}: refused by the engine (would draft {want:?})");
                    continue;
                }
            }
            let e = Arc::new(engine);
            let mut v = Vec::new();
            let mut temps = Vec::new();
            let mut tot = 0;
            for _ in 0..runs {
                std::thread::sleep(std::time::Duration::from_secs(cool));
                temps.push(gpu_temp());
                match users(&e, &reqs, &alone, one_by_one) {
                    Ok((s, n)) => {
                        v.push(s);
                        tot = n;
                    }
                    Err(why) => {
                        println!("FAIL: {n_users} users, {m}: {why}");
                        std::process::exit(1);
                    }
                }
            }
            let each: Vec<String> = v.iter().map(|s| format!("{s:.1}")).collect();
            println!(
                "{n_users} users, {m}: {:.1} tokens/s in total (runs {}; {tot} of {} tokens; every reply full and identical to it alone; GPU C before runs {})",
                median(v.clone()),
                each.join(", "),
                n_users.saturating_mul(users_tokens),
                temps.join(", ")
            );
            engine = Arc::try_unwrap(e).ok().expect("scheduler still holds the engine");
        }
    }
}
