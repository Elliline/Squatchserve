//! MTP drafting on a set of chat prompts, greedy, one user: what a drafting
//! comparison with another engine needs, per prompt and in total.
//!
//!   mtpcmp <model_dir> <prompts.json> [--modes plain,mtp1,mtp2] [--tokens 512]
//!          [--runs 1] [--cool 10] [--out FILE.jsonl]
//!
//! `prompts.json`: a list of {"id": ..., "msg": ...} (user messages; thinking
//! off, as the dflash2 example and the vLLM comparison send them). For every
//! prompt and mode: the reply's tokens, decode speed (tokens after the first
//! over the seconds after the first, as `dflash2`), drafting steps, each
//! draft position's checks and keeps, seconds drafting and verifying, and
//! whether the ids equal plain decoding's (the first mode must be plain).
//! The totals weigh each prompt by its tokens: all tokens after the first
//! over all decode seconds.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{DrafterKind, Engine, GenRequest};
use squatchserve_core::json::{self, Value};
use squatchserve_core::model::LoadOptions;
use squatchserve_core::sampling::SamplingParams;
use std::io::Write;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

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

fn set_mode(engine: &mut Engine, mode: &str) {
    if mode == "plain" {
        engine.drafter = DrafterKind::Off;
    } else if let Some(n) = mode.strip_prefix("mtp") {
        // mtpN: N drafts every step; mtpNa: adaptive, at most N
        let (n, adaptive) = match n.strip_suffix('a') {
            Some(n) => (n, true),
            None => (n, false),
        };
        engine.drafter = DrafterKind::Mtp;
        engine.mtp_drafts = n.parse().expect("mtpN or mtpNa");
        engine.mtp_adaptive = adaptive;
    } else {
        panic!("mode {mode:?}: plain, mtpN or mtpNa");
    }
}

#[derive(Default)]
struct Total {
    tokens: usize,
    seconds: f64,
    steps: usize,
    checked: [usize; squatchserve_core::spec::MAX_DRAFTS],
    kept: [usize; squatchserve_core::spec::MAX_DRAFTS],
    draft_s: f64,
    verify_s: f64,
    same: usize,
    prompts: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: mtpcmp <model_dir> <prompts.json> ..."));
    let prompts = json::parse(&std::fs::read_to_string(args.get(2).expect("usage: mtpcmp <model_dir> <prompts.json> ...")).expect("prompts file")).expect("prompts JSON");
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let modes: Vec<String> = flag("--modes").unwrap_or("plain,mtp1,mtp2".into()).split(',').map(|s| s.trim().to_string()).collect();
    assert_eq!(modes[0], "plain", "the first mode must be plain (the ids every other mode is checked against)");
    let tokens: usize = flag("--tokens").and_then(|s| s.parse().ok()).unwrap_or(512);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let cool: u64 = flag("--cool").and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut out = flag("--out").map(|f| std::fs::OpenOptions::new().create_new(true).write(true).open(&f).unwrap_or_else(|e| panic!("--out {f}: {e}")));
    let list: Vec<(String, String)> = prompts
        .as_array()
        .expect("a list of prompts")
        .iter()
        .map(|p| (p.get("id").and_then(Value::as_str).expect("id").to_string(), p.get("msg").and_then(Value::as_str).expect("msg").to_string()))
        .collect();

    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let cancel = AtomicBool::new(false);
    for m in &modes {
        set_mode(&mut engine, m);
        let _ = engine.generate(&req("Say hi.", 16), &cancel, &mut |_| {}).unwrap();
    }
    let mut totals: Vec<Total> = modes.iter().map(|_| Total::default()).collect();
    println!("| prompt | mode | tokens | tok/s | steps | kept at 1 / 2 / 3 | draft ms/step | verify ms/step | same as plain |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for (id, msg) in &list {
        let mut plain_ids: Option<Vec<u32>> = None;
        for (mi, mode) in modes.iter().enumerate() {
            set_mode(&mut engine, mode);
            let mut speeds = vec![];
            let mut last = None;
            for _ in 0..runs {
                std::thread::sleep(std::time::Duration::from_secs(cool));
                let r = engine.generate(&req(msg, tokens), &cancel, &mut |_| {}).unwrap();
                let n = r.output_ids.len();
                speeds.push(if n > 1 { (n - 1) as f64 / r.decode_seconds } else { 0.0 });
                if let Some(prev) = &last {
                    let prev: &squatchserve_core::engine::GenResult = prev;
                    assert_eq!(prev.output_ids, r.output_ids, "{id} {mode}: two runs differ");
                }
                last = Some(r);
            }
            let r = last.unwrap();
            speeds.sort_by(|a, b| a.total_cmp(b));
            let speed = speeds[speeds.len() / 2];
            let n = r.output_ids.len();
            let same = match &plain_ids {
                None => {
                    plain_ids = Some(r.output_ids.clone());
                    true
                }
                Some(p) => *p == r.output_ids,
            };
            let t = &mut totals[mi];
            t.tokens += n.saturating_sub(1);
            t.seconds += if speed > 0.0 { n.saturating_sub(1) as f64 / speed } else { 0.0 };
            t.same += same as usize;
            t.prompts += 1;
            let (mut kept_s, mut dms, mut vms) = ("-".to_string(), "-".to_string(), "-".to_string());
            let mut rec = vec![
                ("id", Value::str(id)),
                ("mode", Value::str(mode)),
                ("tokens", Value::int(n as i64)),
                ("tok_s", Value::float(speed)),
                ("same_as_plain", Value::Bool(same)),
                ("prompt_ids", Value::Array(engine.prompt_ids(&req(msg, tokens)).unwrap().0.iter().map(|&x| Value::int(x as i64)).collect())),
                ("ids", Value::Array(r.output_ids.iter().map(|&x| Value::int(x as i64)).collect())),
            ];
            if let Some(s) = &r.spec {
                t.steps += s.steps;
                for j in 0..s.checked_at.len().min(t.checked.len()) {
                    t.checked[j] += s.checked_at[j];
                    t.kept[j] += s.kept_at[j];
                }
                t.draft_s += s.draft_s;
                t.verify_s += s.verify_s;
                let k: usize = mode.trim_start_matches("mtp").trim_end_matches('a').parse().unwrap_or(0);
                kept_s = (0..k.min(3)).map(|j| format!("{}/{}", s.kept_at[j], s.checked_at[j])).collect::<Vec<_>>().join(" ");
                dms = format!("{:.2}", 1e3 * s.draft_s / s.steps.max(1) as f64);
                vms = format!("{:.2}", 1e3 * s.verify_s / s.steps.max(1) as f64);
                rec.push(("steps", Value::int(s.steps as i64)));
                rec.push(("checked_at", Value::Array(s.checked_at.iter().map(|&x| Value::int(x as i64)).collect())));
                rec.push(("kept_at", Value::Array(s.kept_at.iter().map(|&x| Value::int(x as i64)).collect())));
                rec.push(("draft_s", Value::float(s.draft_s)));
                rec.push(("verify_s", Value::float(s.verify_s)));
            }
            println!("| {id} | {mode} | {n} | {speed:.1} | {} | {kept_s} | {dms} | {vms} | {} |", r.spec.as_ref().map_or(0, |s| s.steps), if same { "yes" } else { "NO" });
            if let Some(f) = out.as_mut() {
                writeln!(f, "{}", json::to_string(&Value::obj(rec))).unwrap();
            }
        }
    }
    println!();
    println!("| mode | prompts | tokens | tok/s (all tokens / all seconds) | tokens a step | kept at 1 | kept at 2 | kept at 3 | draft ms/step | verify ms/step | same as plain |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for (m, t) in modes.iter().zip(&totals) {
        let pct = |j: usize| if t.checked[j] > 0 { format!("{:.1}% ({}/{})", 100.0 * t.kept[j] as f64 / t.checked[j] as f64, t.kept[j], t.checked[j]) } else { "-".into() };
        let per = if t.steps > 0 { format!("{:.2}", 1.0 + t.kept.iter().sum::<usize>() as f64 / t.steps as f64) } else { "1".into() };
        let (d, v) = if t.steps > 0 { (format!("{:.2}", 1e3 * t.draft_s / t.steps as f64), format!("{:.2}", 1e3 * t.verify_s / t.steps as f64)) } else { ("-".into(), "-".into()) };
        println!(
            "| {m} | {} | {} | {:.1} | {per} | {} | {} | {} | {d} | {v} | {}/{} |",
            t.prompts,
            t.tokens,
            t.tokens as f64 / t.seconds.max(1e-9),
            pct(0),
            pct(1),
            pct(2),
            t.same,
            t.prompts
        );
    }
}
