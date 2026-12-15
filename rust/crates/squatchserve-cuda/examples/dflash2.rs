//! Writing speed with plain decoding, MTP drafting and the DFlash2 block
//! drafter on Sparky, greedy, single user, plus 8-user totals.
//!
//!   dflash2 <model_dir> <drafter_dir> [--modes plain,mtp1,mtp3,b3,b4,b6,b8]
//!           [--kinds chat,code] [--tokens 512] [--runs 3] [--cool 40]
//!           [--taps mix] [--users 8] [--users-modes plain,b4] [--users-tokens 256]
//!
//! Every cell is the middle of `--runs` runs, each after `--cool` seconds
//! of rest, with the GPU temperature (nvidia-smi) before each run. Speed is
//! tokens after the first over the time after the first (as `sampled.rs`).
//! Drafted text is checked against plain greedy text token for token.
//! `--taps mix,mean` compares the two ways of reading the target layers
//! first (drafts kept per step at block 8) and continues with the better.
//! `--users N` runs N requests at once through the scheduler (4 chat, 4
//! code) and reports their total tokens per second.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::dflash::DFlash2;
use squatchserve_core::engine::{DrafterKind, Engine, Event, GenRequest, Scheduler, SchedulerConfig};
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, TapKind};
use squatchserve_core::sampling::SamplingParams;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

const CODE: &str = "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.";
const CHAT: &str = "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.";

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

fn gpu_temp() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "?".into())
}

/// Set the engine to a mode: plain, mtpN (N MTP drafts) or bN (DFlash2,
/// block N).
fn set_mode(engine: &mut Engine, mode: &str) {
    if mode == "plain" {
        engine.drafter = DrafterKind::Off;
    } else if let Some(n) = mode.strip_prefix("mtp") {
        engine.drafter = DrafterKind::Mtp;
        engine.mtp_drafts = n.parse().expect("mtpN");
        engine.mtp_adaptive = false;
    } else if let Some(b) = mode.strip_prefix('b') {
        engine.drafter = DrafterKind::DFlash2;
        engine.dflash_drafts = b.parse::<usize>().ok().and_then(|b| b.checked_sub(1)).expect("mode bN needs N of 1 or more");
    } else {
        panic!("mode {mode:?}: plain, mtpN or bN");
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
        m if m.starts_with("mtp") => m[3..].parse().unwrap(),
        m => m[1..].parse::<usize>().unwrap().saturating_sub(1),
    };
    if mode != "plain" && want != Some(k) {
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
        if k > 0 {
            c.steps += out.drafted / k;
        }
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

fn users(engine: &Arc<Engine>, n: usize, tokens: usize) -> (f64, usize) {
    let sched = Scheduler::start(engine.clone(), SchedulerConfig { max_queue: 32, max_batch: n.min(8) });
    let t = Instant::now();
    let subs: Vec<_> = (0..n).map(|i| sched.submit(req(if i % 2 == 0 { CHAT } else { CODE }, tokens)).unwrap()).collect();
    let mut total = 0;
    for s in subs {
        for e in s.events.iter() {
            if let Event::Done(r) = e {
                total += r.output_ids.len();
                break;
            }
            if let Event::Error(e) = e {
                panic!("request failed: {e:?}");
            }
        }
    }
    let secs = t.elapsed().as_secs_f64();
    drop(sched);
    (total as f64 / secs, total)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: dflash2 <model_dir> <drafter_dir> ..."));
    let ddir = std::path::PathBuf::from(args.get(2).expect("usage: dflash2 <model_dir> <drafter_dir> ..."));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let modes = list(&flag("--modes").unwrap_or("plain,mtp1,mtp3,b3,b4,b6,b8".into()));
    let kinds = list(&flag("--kinds").unwrap_or("chat,code".into()));
    let tokens: usize = flag("--tokens").and_then(|s| s.parse().ok()).unwrap_or(512);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let cool: u64 = flag("--cool").and_then(|s| s.parse().ok()).unwrap_or(40);
    let taps = list(&flag("--taps").unwrap_or("mix".into()));
    let n_users: usize = flag("--users").and_then(|s| s.parse().ok()).unwrap_or(0);
    let users_modes = list(&flag("--users-modes").unwrap_or("plain".into()));
    let users_tokens: usize = flag("--users-tokens").and_then(|s| s.parse().ok()).unwrap_or(256);

    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let t = Instant::now();
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    println!("# cuda, loaded in {:.1} s; invariant_rows {}; GPU {} C", t.elapsed().as_secs_f64(), engine.model.backend.invariant_rows(), gpu_temp());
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
                let steps = (out.drafted / 7).max(1);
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

    println!("| kind | mode | tok/s | tokens a step | drafts kept | GPU C before runs | same as plain |");
    println!("|---|---|---|---|---|---|---|");
    for kind in &kinds {
        let msg = if kind == "code" { CODE } else { CHAT };
        let mut plain = None;
        for mode in &modes {
            let Some(c) = cell(&mut engine, mode, msg, tokens, runs, cool, &mut plain) else { continue };
            let per = if c.steps > 0 { format!("{:.2}", 1.0 + c.kept as f64 / c.steps as f64) } else { "-".into() };
            let kept = if c.drafted > 0 { format!("{}/{} ({:.0}%)", c.kept, c.drafted, 100.0 * c.kept as f64 / c.drafted as f64) } else { "-".into() };
            let same = if mode == "plain" || plain.is_none() { "-" } else if c.same { "yes" } else { "NO" };
            println!("| {kind} | {mode} | {:.1} | {per} | {kept} | {} | {same} |  ({} tokens)", c.speed, c.temps.join(", "), c.tokens);
        }
    }

    if n_users > 0 {
        let mut engine = engine;
        for m in &users_modes {
            set_mode(&mut engine, m);
            let e = Arc::new(engine);
            std::thread::sleep(std::time::Duration::from_secs(cool));
            let temp = gpu_temp();
            let mut v = Vec::new();
            let mut tot = 0;
            for _ in 0..runs {
                let (s, n) = users(&e, n_users, users_tokens);
                v.push(s);
                tot = n;
            }
            println!("{n_users} users, {m}: {:.1} tokens/s in total ({tot} tokens per run; GPU {temp} C)", median(v));
            engine = Arc::try_unwrap(e).ok().expect("scheduler still holds the engine");
        }
    }
}
