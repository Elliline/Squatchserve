//! Sampled MTP drafting speed: writing speed of sampled replies, plain vs
//! drafted, on chosen reference prompts (their prompt_ids).
//!   sampled <model_dir> <reference.json> [prompt ids, e.g. code,prose] [new_tokens] [replies] [drafts,...]
//! Sampling: Qwen's non-thinking settings (temperature 0.7, top-p 0.8,
//! top-k 20, presence 1.5), a different seed per reply. Plain and drafted
//! replies use the same seeds (the replies differ: drafting uses the random
//! numbers differently), so the speeds compare like with like on average.

use squatchserve_core::engine::Engine;
use squatchserve_core::json;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::sampling::SamplingParams;
use squatchserve_core::spec::MtpOptions;
use squatchserve_core::spec_check::reply;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: sampled <model_dir> <reference.json> [prompt ids] [new_tokens] [replies] [drafts,...]");
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&args[1]);
    let refj = json::parse(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let which: Vec<String> = args.get(3).map(|s| s.split(',').map(String::from).collect()).unwrap_or(vec!["code".into(), "prose".into()]);
    let new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(128);
    let replies: u64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
    let drafts: Vec<usize> = args.get(6).map(|s| s.split(',').map(|d| d.parse().unwrap()).collect()).unwrap_or(vec![1]);
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let params = SamplingParams::qwen_non_thinking();
    eprintln!(
        "sampling: temperature {}, top-p {}, top-k {}, presence {}, repetition {}",
        params.temperature, params.top_p, params.top_k, params.presence_penalty, params.repetition_penalty
    );
    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    for p in refj.get("prompts").and_then(|v| v.as_array()).unwrap() {
        let id = p.get("id").and_then(|v| v.as_str()).unwrap().to_string();
        if which.contains(&id) {
            let ids: Vec<u32> = p.get("prompt_ids").and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect();
            prompts.push((id, ids));
        }
    }
    assert!(!prompts.is_empty(), "none of {which:?} is a reference prompt");
    // warm-up (both paths)
    reply(&engine, &prompts[0].1, 8, &params, 1, None).unwrap();
    reply(&engine, &prompts[0].1, 8, &params, 1, Some(MtpOptions { max_drafts: 1, adaptive: false, sampled: true })).unwrap();
    for (id, ids) in &prompts {
        let mut line = format!("{id:<14}");
        let mut plain_rate = 0.0;
        for d in std::iter::once(0).chain(drafts.iter().copied()) {
            let mtp = (d > 0).then(|| MtpOptions { max_drafts: d, adaptive: false, sampled: true });
            let (mut toks, mut secs, mut acc, mut prop) = (0usize, 0f64, 0usize, 0usize);
            for seed in 0..replies {
                // time the writing only: the prompt is read in `reply` too,
                // so read it separately first and subtract
                let t = Instant::now();
                let (out, (a, p)) = reply(&engine, ids, new, &params, 1000 + seed, mtp.clone()).unwrap();
                let total = t.elapsed().as_secs_f64();
                let t = Instant::now();
                reply(&engine, ids, 1, &params, 1000 + seed, mtp.clone()).unwrap();
                let first = t.elapsed().as_secs_f64();
                toks += out.len() - 1;
                secs += total - first;
                acc += a;
                prop += p;
            }
            let rate = toks as f64 / secs;
            if d == 0 {
                plain_rate = rate;
                line += &format!(" | plain {rate:6.2} tok/s");
            } else {
                line += &format!(
                    " | {d} draft{} {rate:6.2} tok/s ({:+.0}%), {:.0}% accepted",
                    if d == 1 { "" } else { "s" },
                    100.0 * (rate / plain_rate - 1.0),
                    100.0 * acc as f64 / prop.max(1) as f64
                );
            }
        }
        println!("{line}");
    }
}
