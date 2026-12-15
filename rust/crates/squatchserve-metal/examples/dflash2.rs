//! Writing speed with plain decoding, MTP drafting and the DFlash2 block
//! drafter on Metal (the Mac Studio), greedy, single user, plus 8-user
//! totals. The Metal copy of squatchserve-cuda's dflash2 example.
//!
//!   cargo run --release -p squatchserve-metal --example dflash2 -- \
//!       <model_dir> <drafter_dir> [--mtp-dir <FP8 folder, for MLX files>]
//!       [--modes plain,mtp,auto,mtp1,mtp3,b3,b4] [--kinds chat,code,prose] [--tokens 512]
//!       [--runs 3] [--cool 40] [--taps mix] [--configs v65536:c0.1]
//!       [--users 8] [--users-modes plain,b4] [--users-tokens 256] [--profile]
//!
//! Modes: plain; mtp = the engine's own MTP setting for this backend (on
//! Metal: adaptive drafting); auto = the engine's automatic choice (DFlash2
//! for code-looking requests, else MTP: Metal's default); mtpN = N MTP
//! drafts every step; bN = DFlash2 with blocks of N (at most
//! `invariant_rows`: an engine-refused block is reported, not run).
//! Every cell is the middle of `--runs` runs, each after `--cool` seconds
//! of rest, with the Mac's thermal pressure level (`notifyutil`; the chip
//! temperature itself needs sudo) before each run. Speed is
//! tokens after the first over the time after the first (as `sampled.rs`).
//! Drafted text is checked against plain greedy text token for token.
//! `--taps mix,mean` compares the two ways of reading the target layers
//! first (drafts kept per step at the biggest block this backend checks)
//! and continues with the better.
//! `--users N` runs N requests at once through the scheduler (the essay
//! prompts of `serve.rs`, which don't stop early), each read on its own
//! thread as a real client would, and reports their total tokens per
//! second. It fails, naming the user, if any reply is cut off, comes back
//! short of `--users-tokens`, or differs from the same request run alone.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::dflash::DFlash2;
use squatchserve_core::engine::{DrafterKind, Engine, Event, FinishReason, GenRequest, Scheduler, SchedulerConfig};
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, TapKind};
use squatchserve_core::sampling::SamplingParams;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

const CODE: &str = "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.";
const CHAT: &str = "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.";
/// A long chat-style reply (the chat prompt stops after a few dozen
/// tokens): kind `prose`.
const PROSE: &str = "Write a long, detailed essay about the history of lighthouses. Use at least 800 words.";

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

/// The Mac's thermal pressure level, without sudo (the chip temperature
/// itself needs sudo): `notifyutil -g com.apple.system.thermalpressurelevel`,
/// 0 = nominal, 1 = moderate, 2 = heavy, 3 = trapping, 4 = sleeping; "?" if
/// it can't be read.
fn thermal_state() -> String {
    let Ok(o) = std::process::Command::new("/usr/bin/notifyutil").args(["-g", "com.apple.system.thermalpressurelevel"]).output() else { return "?".into() };
    if !o.status.success() {
        return "?".into();
    }
    let text = String::from_utf8_lossy(&o.stdout);
    let level = text.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok());
    match level {
        Some(0) => "nominal".into(),
        Some(1) => "MODERATE".into(),
        Some(2) => "HEAVY".into(),
        Some(n) => format!("LEVEL {n}"),
        None => "?".into(),
    }
}

/// Set the engine to a mode: plain, mtp (engine default), auto (per
/// request), mtpN (N MTP drafts) or bN (DFlash2, block N).
fn set_mode(engine: &mut Engine, mode: &str, mtp_default: (usize, bool)) {
    if mode == "plain" {
        engine.drafter = DrafterKind::Off;
    } else if mode == "mtp" {
        engine.drafter = DrafterKind::Mtp;
        (engine.mtp_drafts, engine.mtp_adaptive) = mtp_default;
    } else if mode == "auto" {
        // what the engine does by default on Metal with the drafter given:
        // DFlash2 (default block) for code-looking requests, else MTP
        engine.drafter = DrafterKind::Auto;
        (engine.mtp_drafts, engine.mtp_adaptive) = mtp_default;
        engine.dflash_drafts = squatchserve_core::engine::dflash2_default_block(engine.model.backend.name()) - 1;
    } else if let Some(n) = mode.strip_prefix("mtp") {
        engine.drafter = DrafterKind::Mtp;
        engine.mtp_drafts = n.parse().expect("mtpN");
        engine.mtp_adaptive = false;
    } else if let Some(b) = mode.strip_prefix('b') {
        engine.drafter = DrafterKind::DFlash2;
        engine.dflash_drafts = b.parse::<usize>().ok().and_then(|b| b.checked_sub(1)).expect("mode bN needs N of 1 or more");
    } else {
        panic!("mode {mode:?}: plain, mtp, auto, mtpN or bN");
    }
}

struct Cell {
    speed: f64,
    temps: Vec<String>,
    kept: usize,
    drafted: usize,
    steps: usize,
    same: bool,
    /// tokens made by steps, over all runs
    tokens: usize,
    /// the last run's reply length
    last_len: usize,
}

fn cell(engine: &mut Engine, mode: &str, mtp_default: (usize, bool), msg: &str, tokens: usize, runs: usize, cool: u64, plain: &mut Option<Vec<u32>>) -> Option<Cell> {
    set_mode(engine, mode, mtp_default);
    let p = SamplingParams::greedy();
    let want = if mode == "plain" { None } else { engine.drafts_for(&p).map(|o| o.max_drafts) };
    let k = match mode {
        "plain" => 0,
        "mtp" | "auto" => mtp_default.0,
        m if m.starts_with("mtp") => m[3..].parse().unwrap(),
        m => m[1..].parse::<usize>().unwrap().saturating_sub(1),
    };
    if mode == "mtp" && want.is_none() {
        let why = if engine.model.mtp.is_none() { "no MTP head loaded (an MLX folder needs --mtp-dir)" } else { "the engine doesn't draft by default here" };
        println!("{mode}: {why}");
        return None;
    }
    if mode != "plain" && mode != "mtp" && mode != "auto" && want != Some(k) {
        println!("{mode}: refused by the engine (would draft {want:?})");
        return None;
    }
    let cancel = AtomicBool::new(false);
    let mut c = Cell { speed: 0.0, temps: Vec::new(), kept: 0, drafted: 0, steps: 0, same: true, tokens: 0, last_len: 0 };
    let mut speeds = Vec::new();
    for _ in 0..runs {
        std::thread::sleep(std::time::Duration::from_secs(cool));
        c.temps.push(thermal_state());
        let out = engine.generate(&req(msg, tokens), &cancel, &mut |_| {}).unwrap();
        speeds.push(out.output_ids.len().saturating_sub(1) as f64 / out.decode_seconds);
        c.kept += out.accepted;
        c.drafted += out.drafted;
        c.steps += out.draft_steps;
        // tokens made by steps: all but the first (from the prompt pass)
        c.tokens += out.output_ids.len().saturating_sub(1);
        c.last_len = out.output_ids.len();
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
        for b in (2..=engine.model.backend.invariant_rows().min(dr.cfg.block_size)).collect::<Vec<usize>>() {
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
    let mtp_dir = args.iter().position(|a| a == "--mtp-dir").and_then(|i| args.get(i + 1)).map(std::path::PathBuf::from);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let modes = list(&flag("--modes").unwrap_or("plain,mtp,mtp1,mtp3,b3,b4".into()));
    let kinds = list(&flag("--kinds").unwrap_or("chat,code".into()));
    let tokens: usize = flag("--tokens").and_then(|s| s.parse().ok()).unwrap_or(512);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let cool: u64 = flag("--cool").and_then(|s| s.parse().ok()).unwrap_or(40);
    let taps = list(&flag("--taps").unwrap_or("mix".into()));
    // drafter settings to compare: "vVOCAB:cCUTOFF" each (v0 = whole head,
    // c0 = no cutoff), or "loaded" = as loaded (the defaults, or the
    // SQUATCHSERVE_DFLASH2_VOCAB/_CUTOFF settings). The CUDA copy defaults
    // to v0:c0, which turns both of Sparky's speed-ups off; here the default
    // is the drafter as it ships.
    let mut configs = list(&flag("--configs").unwrap_or("loaded".into()));
    if configs.is_empty() {
        configs.push("loaded".into());
    }
    let n_users: usize = flag("--users").and_then(|s| s.parse().ok()).unwrap_or(0);
    let users_modes = list(&flag("--users-modes").unwrap_or("plain".into()));
    let one_by_one = args.iter().any(|a| a == "--users-read-one-by-one");
    let users_tokens: usize = flag("--users-tokens").and_then(|s| s.parse().ok()).unwrap_or(256);

    let be = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let t = Instant::now();
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, mtp_dir, ..Default::default() }).unwrap();
    // the engine's own MTP setting (what `mtp` mode measures)
    let mtp_default = (engine.mtp_drafts, engine.mtp_adaptive);
    println!(
        "# metal, loaded in {:.1} s; invariant_rows {}; MTP default {} drafts{}; thermal {}",
        t.elapsed().as_secs_f64(),
        engine.model.backend.invariant_rows(),
        mtp_default.0,
        if mtp_default.1 { " (adaptive)" } else { "" },
        thermal_state()
    );
    let tap_of = |s: &str| match s {
        "mix" => TapKind::NextMix,
        "mean" => TapKind::StreamMean,
        o => panic!("tap {o:?}: mix or mean"),
    };
    // warm-up
    let cancel = AtomicBool::new(false);
    engine.dflash = Some(DFlash2::load(&ddir, &engine.model, tap_of(&taps[0])).unwrap());
    // the drafter's settings as loaded, restored by the `loaded` config
    let as_loaded = |dr: &DFlash2| (dr.cutoff, if dr.head_vocab() == dr.cfg.vocab { 0 } else { dr.head_vocab() - 384 });
    let mut loaded = as_loaded(engine.dflash.as_ref().unwrap());
    for m in ["plain", "mtp", "mtp1", "b4"] {
        set_mode(&mut engine, m, mtp_default);
        let _ = engine.generate(&req(CODE, 32), &cancel, &mut |_| {}).unwrap();
    }

    if args.iter().any(|a| a == "--profile") {
        profile(&engine, tokens);
        return;
    }

    // which target tensor the drafter reads: the one it keeps more drafts with
    // (at the biggest block this backend checks)
    if taps.len() > 1 {
        let mut best = (0.0f64, taps[0].clone());
        for tp in &taps {
            engine.dflash = Some(DFlash2::load(&ddir, &engine.model, tap_of(tp)).unwrap());
            let mut line = format!("tap {tp}:");
            let mut tot = 0.0;
            for (kind, msg) in [("chat", CHAT), ("code", CODE)] {
                let top = engine.model.backend.invariant_rows().min(engine.dflash.as_ref().unwrap().cfg.block_size);
                set_mode(&mut engine, &format!("b{top}"), mtp_default);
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
        loaded = as_loaded(engine.dflash.as_ref().unwrap());
    }

    println!("| kind | mode | setting | tok/s | tokens a step | drafts kept | thermal pressure before runs | same as plain |");
    println!("|---|---|---|---|---|---|---|---|");
    for kind in &kinds {
        let msg = match kind.as_str() {
            "code" => CODE,
            "chat" => CHAT,
            "prose" => PROSE,
            o => panic!("kind {o:?}: chat, code or prose"),
        };
        let mut plain = None;
        let runs_of: Vec<(String, String)> = modes
            .iter()
            .flat_map(|m| if m.starts_with('b') { configs.iter().map(|c| (m.clone(), c.clone())).collect::<Vec<_>>() } else { vec![(m.clone(), "-".into())] })
            .collect();
        for (mode, conf) in &runs_of {
            if conf == "loaded" {
                // back to the drafter as loaded (an earlier vN:cX changed it)
                let mut dr = engine.dflash.take().unwrap();
                dr.cutoff = loaded.0;
                dr.set_head_vocab(&engine.model, loaded.1).unwrap();
                println!("(drafter as loaded: head of {} tokens, cutoff {})", dr.head_vocab(), dr.cutoff);
                engine.dflash = Some(dr);
            } else if conf != "-" {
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
            let Some(c) = cell(&mut engine, mode, mtp_default, msg, tokens, runs, cool, &mut plain) else { continue };
            // tokens a step over the whole reply: each step (drafting or
            // plain) gives the target's own token plus the drafts kept, so
            // steps = tokens - kept; for adaptive MTP the drafting steps alone
            // would overstate it
            let total = c.tokens;
            let per = if c.drafted > 0 && total > c.kept { format!("{:.2}", total as f64 / (total - c.kept) as f64) } else { "-".into() };
            let mode = if mode == "mtp" { format!("mtp (engine default: {}{})", engine.mtp_drafts, if engine.mtp_adaptive { ", adaptive" } else { "" }) } else { mode.clone() };
            let kept = if c.drafted > 0 { format!("{}/{} ({:.0}%)", c.kept, c.drafted, 100.0 * c.kept as f64 / c.drafted as f64) } else { "-".into() };
            let same = if mode == "plain" || plain.is_none() { "-" } else if c.same { "yes" } else { "NO" };
            println!("| {kind} | {mode} | {conf} | {:.1} | {per} | {kept} | {} | {same} |  ({} tokens)", c.speed, c.temps.join(", "), c.last_len);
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
        set_mode(&mut engine, "plain", mtp_default);
        let never = AtomicBool::new(false);
        let alone: Vec<Vec<u32>> = reqs.iter().map(|r| engine.generate(r, &never, &mut |_| {}).expect("request alone").output_ids).collect();
        for (i, a) in alone.iter().enumerate() {
            if a.len() < users_tokens {
                eprintln!("FAIL: user {}'s prompt stops by itself after {} of {users_tokens} tokens, so it can't test full-length replies", i + 1, a.len());
                std::process::exit(1);
            }
        }
        for m in &users_modes {
            set_mode(&mut engine, m, mtp_default);
            let e = Arc::new(engine);
            let mut v = Vec::new();
            let mut temps = Vec::new();
            let mut tot = 0;
            for _ in 0..runs {
                std::thread::sleep(std::time::Duration::from_secs(cool));
                temps.push(thermal_state());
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
                "{n_users} users, {m}: {:.1} tokens/s in total (runs {}; {tot} of {} tokens; every reply full and identical to it alone; thermal pressure before runs {})",
                median(v.clone()),
                each.join(", "),
                n_users.saturating_mul(users_tokens),
                temps.join(", ")
            );
            engine = Arc::try_unwrap(e).ok().expect("scheduler still holds the engine");
        }
    }
}
