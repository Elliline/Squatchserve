//! MTP drafting: checks that drafted greedy output is token-for-token the
//! same as plain greedy output, and times both.
//!   mtp <model_dir> <reference.json> [new_tokens] [drafts,...]
//! Uses the reference suite's prompts (their prompt_ids) plus a 2,048-token
//! prompt. Exits non-zero if any output differs.

use squatchserve_core::backend::Backend;
use squatchserve_core::json;
use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::spec::{greedy, greedy_mtp, greedy_mtp_with, MtpOptions};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let refj = json::parse(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    // "2" = two drafts every step, "a3" = adaptive, at most three
    let drafts: Vec<String> = args.get(4).map(|s| s.split(',').map(String::from).collect()).unwrap_or(vec!["1".into(), "2".into(), "3".into()]);
    let opts = |d: &str| match d.strip_prefix('a') {
        Some(m) => MtpOptions { max_drafts: m.parse().unwrap(), adaptive: true, sampled: false },
        None => MtpOptions { max_drafts: d.parse().unwrap(), adaptive: false, sampled: false },
    };
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    for p in refj.get("prompts").and_then(|v| v.as_array()).unwrap() {
        let id = p.get("id").and_then(|v| v.as_str()).unwrap().to_string();
        let ids: Vec<u32> = p.get("prompt_ids").and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect();
        prompts.push((id, ids));
    }
    // a 2,048-token prompt: the long-context prompt's ids, repeated/cut
    let base = prompts.iter().max_by_key(|p| p.1.len()).unwrap().1.clone();
    let long: Vec<u32> = base.iter().cycle().take(2048).cloned().collect();
    prompts.push(("long-2048".into(), long));
    // warm-up
    greedy(&model, &prompts[0].1, 4, &[]).unwrap();
    greedy_mtp(&model, &prompts[0].1, 8, 2, &[]).unwrap();
    let mut bad = 0;
    let mut tot_plain = 0.0;
    let mut tot = vec![0.0f64; drafts.len()];
    let mut acc = vec![(0usize, 0usize, 0usize); drafts.len()];
    for (id, ids) in &prompts {
        be.synchronize().unwrap();
        let t = Instant::now();
        let (want, f0) = greedy(&model, ids, new, &[]).unwrap();
        be.synchronize().unwrap();
        // writing speed: tokens after the first, over the time after it
        let tp = t.elapsed().as_secs_f64() - f0;
        tot_plain += tp;
        let mut line = format!("{id:14} plain {:6.2} tok/s", (want.len() - 1) as f64 / tp);
        for (i, k) in drafts.iter().enumerate() {
            let t = Instant::now();
            let (got, s) = greedy_mtp_with(&model, ids, new, &opts(k), &[]).unwrap();
            be.synchronize().unwrap();
            let tk = t.elapsed().as_secs_f64() - s.first_s;
            tot[i] += tk;
            acc[i].0 += s.accepted;
            acc[i].1 += s.drafted;
            acc[i].2 += s.steps;
            let same = got == want;
            if !same {
                bad += 1;
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                line += &format!(" | k={k} DIFFERS at token {at} (len {} vs {})", got.len(), want.len());
            } else {
                line += &format!(
                    " | k={k} {:6.2} tok/s, {:.0}% accepted, {:.2} tok/step, draft {:.0} ms verify {:.0} ms",
                    (got.len() - 1) as f64 / tk,
                    100.0 * s.accepted as f64 / s.drafted.max(1) as f64,
                    (got.len() - 1) as f64 / s.steps.max(1) as f64,
                    1000.0 * s.draft_s,
                    1000.0 * s.verify_s
                );
            }
        }
        println!("{line}");
    }
    let n = (prompts.len() * (new - 1)) as f64;
    print!("TOTAL plain {:.2} tok/s", n / tot_plain);
    for (i, k) in drafts.iter().enumerate() {
        print!(" | k={k} {:.2} tok/s ({:.0}% accepted, {:.2} tokens per verify)", n / tot[i], 100.0 * acc[i].0 as f64 / acc[i].1.max(1) as f64, 1.0 + acc[i].0 as f64 / acc[i].2.max(1) as f64);
    }
    println!();
    if bad > 0 {
        println!("RESULT: {bad} drafted runs DIFFER from plain greedy");
        std::process::exit(1);
    }
    println!("RESULT: drafted output identical to plain greedy on every prompt");
}
