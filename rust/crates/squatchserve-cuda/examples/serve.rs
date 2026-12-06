//! The engine's scheduler under load: N users at once, each sending one of
//! the reference prompts (greedy, `new` tokens). Checks every output is
//! what the same request gives run alone, and reports time to first token,
//! each user's writing speed and the total.
//!   serve <model_dir> <reference_dir> [new_tokens] [users, e.g. 1,4] [long]
//! With `long`, each user's prompt is padded to about 2,048 tokens (the
//! long-context prompt's messages repeated).

use squatchserve_core::chat::ChatOptions;
use squatchserve_core::engine::{Engine, Event, GenRequest, Scheduler, SchedulerConfig};
use squatchserve_core::json::Value;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::reference::Reference;
use squatchserve_core::sampling::SamplingParams;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let reference = Reference::load(std::path::Path::new(&args[2])).unwrap();
    let new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let users: Vec<usize> = args.get(4).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1, 4]);
    let long = args.get(5).is_some_and(|s| s == "long");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let engine = Arc::new(Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap());
    let mut reqs: Vec<GenRequest> = reference
        .prompts
        .iter()
        .map(|p| GenRequest {
            messages: p.messages.clone(),
            tools: p.tools.clone(),
            chat: ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() },
            sampling: Some(SamplingParams::greedy()),
            max_tokens: new,
            stop: vec![],
        })
        .collect();
    if args.get(5).is_some_and(|s| s.starts_with("essays")) {
        // distinct long answers (different experts per user, no early stops)
        let topics = ["the history of lighthouses", "how bees make honey", "the water cycle", "building a stone bridge", "the life of a glacier", "how a violin is made", "the first railways", "coral reefs"];
        reqs = topics
            .iter()
            .map(|t| GenRequest {
                messages: vec![squatchserve_core::json::parse(&format!(r#"{{"role":"user","content":"Write a long, detailed essay about {t}. Use at least 800 words."}}"#)).unwrap()],
                tools: None,
                chat: ChatOptions { reasoning_effort: Some(squatchserve_core::chat::ReasoningEffort::parse("off").unwrap()), ..Default::default() },
                sampling: Some(SamplingParams::greedy()),
                max_tokens: new,
                stop: vec![],
            })
            .collect();
    }
    let long = long || args.get(5).is_some_and(|s| s == "essays-long");
    if long {
        // pad each prompt's first user message to about 2,048 tokens
        for r in reqs.iter_mut() {
            let n = engine.prompt_ids(r).unwrap().0.len();
            if let Some(Value::Object(m)) = r.messages.iter_mut().find(|m| m.get("role").and_then(Value::as_str) == Some("user")) {
                if let Some(Value::String(text)) = m.iter_mut().find(|(k, _)| k == "content").map(|(_, v)| v) {
                    let filler = "The quick brown fox jumps over the lazy dog near the riverbank at dawn. ";
                    let mut pad = String::new();
                    while n + engine.tokenizer.encode(&pad, false).len() < 2048 {
                        pad.push_str(filler);
                    }
                    *text = format!("{pad}\n\n{text}");
                }
            }
        }
    }
    // reference outputs: each request alone (no scheduler)
    let never = AtomicBool::new(false);
    let alone: Vec<Vec<u32>> = reqs.iter().map(|r| engine.generate(r, &never, &mut |_| {}).unwrap().output_ids).collect();
    let mut bad = 0;
    for &u in &users {
        let sched = Scheduler::start(engine.clone(), SchedulerConfig::default());
        let t0 = Instant::now();
        let subs: Vec<_> = (0..u).map(|i| (i % reqs.len(), sched.submit(reqs[i % reqs.len()].clone()).unwrap())).collect();
        let handles: Vec<_> = subs
            .into_iter()
            .map(|(k, s)| {
                std::thread::spawn(move || {
                    let mut first = None;
                    let mut out = None;
                    for e in s.events.iter() {
                        match e {
                            Event::Text { .. } if first.is_none() => first = Some(t0.elapsed().as_secs_f64()),
                            Event::Done(r) => {
                                out = Some(r);
                                break;
                            }
                            Event::Error(e) => panic!("request failed: {e}"),
                            _ => {}
                        }
                    }
                    (k, first, out.unwrap(), t0.elapsed().as_secs_f64())
                })
            })
            .collect();
        let res: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let wall = t0.elapsed().as_secs_f64();
        let total_tokens: usize = res.iter().map(|r| r.2.output_ids.len()).sum();
        let mut speeds = Vec::new();
        for (k, _, r, _) in &res {
            if r.output_ids != alone[*k] {
                bad += 1;
                println!("  user prompt {k}: output differs from the request run alone");
            }
            // writing speed: tokens after the first, over the decode time
            speeds.push((r.output_ids.len().saturating_sub(1)) as f64 / r.decode_seconds);
        }
        // time to first token as a user sees it: from sending the request
        // (queue wait included) to the first text
        let ttft: Vec<f64> = res.iter().map(|r| r.1.unwrap_or(r.3)).collect();
        println!(
            "{u} user(s){}: total {:.1} tok/s ({total_tokens} tokens in {:.1} s) | per user {:.1} tok/s (min {:.1}) | time to first token avg {:.2} s, max {:.2} s",
            if long { ", ~2,048-token prompts" } else { "" },
            total_tokens as f64 / wall,
            wall,
            speeds.iter().sum::<f64>() / speeds.len() as f64,
            speeds.iter().cloned().fold(f64::INFINITY, f64::min),
            ttft.iter().sum::<f64>() / ttft.len() as f64,
            ttft.iter().cloned().fold(0.0, f64::max),
        );
        sched.shutdown();
    }
    if bad > 0 {
        println!("RESULT: FAIL ({bad} outputs differ from running alone)");
        std::process::exit(1);
    }
    println!("RESULT: every output identical to the same request run alone");
}
