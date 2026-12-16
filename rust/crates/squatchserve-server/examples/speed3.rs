//! Writing speed with and without MTP drafting, greedy and sampled, on a
//! code prompt and a chat prompt (the prompts of `sampled.rs`), plus prompt
//! reading and time to first token. One model load for the whole grid.
//!
//!   speed3 <model_dir> --backend rocm|vulkan [--weights q4] [--drafts 0,1,2,3]
//!          [--modes greedy,sampled] [--kinds code,chat] [--tokens 256] [--runs 3]
//!          [--seeds 3] [--prefill 512,2048] [--no-gen]
//!
//! Every cell is the middle of `--runs` runs. A greedy run writes one reply;
//! a sampled run writes `--seeds` replies (temperature 0.7, top-p 0.8,
//! top-k 20; run r uses seeds 100r+1..) and counts their tokens and time
//! together. Drafted greedy text is checked against plain greedy text.
//! Drafts above the backend's `invariant_rows() - 1` are refused by the
//! engine and reported as such.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Engine, GenRequest};
use squatchserve_core::json::Value;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::sampling::SamplingParams;
use std::sync::atomic::AtomicBool;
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

fn req(msg: &str, sampling: SamplingParams, max_tokens: usize) -> GenRequest {
    GenRequest {
        messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
        tools: None,
        chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
        sampling: Some(sampling),
        max_tokens,
        stop: vec![],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: speed3 <model_dir> --backend <name> ..."));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").unwrap_or_else(|| "auto".into());
    let weights = flag("--weights").map(|w| squatchserve_core::model::WeightFormat::parse(&w).expect("--weights bf16|fp8|q8|q4")).unwrap_or_default();
    let drafts: Vec<usize> = list(&flag("--drafts").unwrap_or("0,1,2,3".into())).iter().map(|v| v.parse().expect("--drafts")).collect();
    let modes = list(&flag("--modes").unwrap_or("greedy,sampled".into()));
    let kinds = list(&flag("--kinds").unwrap_or("code,chat".into()));
    let tokens: usize = flag("--tokens").and_then(|s| s.parse().ok()).unwrap_or(256);
    let runs: usize = flag("--runs").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let seeds: u64 = flag("--seeds").and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let prefill: Vec<usize> = list(&flag("--prefill").unwrap_or("512,2048".into())).iter().map(|v| v.parse().expect("--prefill")).collect();
    let no_gen = args.iter().any(|a| a == "--no-gen");

    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let t = Instant::now();
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, weights, ..Default::default() }).unwrap();
    // measures MTP, whatever SQUATCHSERVE_DFLASH2 / _DRAFTER say
    engine.drafter = squatchserve_core::engine::DrafterKind::Mtp;
    println!("# {backend}, weights {weights:?}, loaded in {:.1} s; invariant_rows {}", t.elapsed().as_secs_f64(), engine.model.backend.invariant_rows());
    let cancel = AtomicBool::new(false);

    // warm-up (kernels, caches)
    engine.mtp_drafts = 1;
    engine.mtp_drafts_sampled = 1;
    for d in [0usize, 1] {
        engine.mtp_drafts = d;
        let _ = engine.generate(&req(CODE, SamplingParams::greedy(), 32), &cancel, &mut |_| {}).unwrap();
    }

    // prompt reading: the whole prompt through the model, no MTP head
    for &n in &prefill {
        // ordinary prose (bench.rs's paragraph), cut to n tokens
        let para = "The history of the region is long and complicated. Farmers settled the river valleys first, \
            building small villages of timber and stone, and trading grain, wool and salt with the hill people. \
            Over centuries the villages grew into market towns, linked by roads that followed the old drove paths. ";
        let mut ids = Vec::new();
        while ids.len() < n {
            ids.extend(engine.tokenizer.encode(para, false));
        }
        ids.truncate(n);
        let mut v = Vec::new();
        for _ in 0..runs {
            let mut st = engine.model.new_state(n + 8).unwrap();
            let t = Instant::now();
            engine.prefill(&mut st, &ids, None).unwrap();
            v.push(t.elapsed().as_secs_f64());
        }
        let m = median(v);
        println!("prefill {n} tokens: {m:.3} s ({:.0} tokens/s)", n as f64 / m);
    }

    // time to first token, short chat prompt, plain and with 1 draft (the head reads along)
    for d in [0usize, 1] {
        engine.mtp_drafts = d;
        let v: Vec<f64> = (0..runs).map(|_| engine.generate(&req(CHAT, SamplingParams::greedy(), 1), &cancel, &mut |_| {}).unwrap().ttft).collect();
        println!("first token, short prompt, {d} draft(s): {:.3} s", median(v));
    }
    if no_gen {
        return;
    }

    for mode in &modes {
        let greedy = mode == "greedy";
        for kind in &kinds {
            let msg = if kind == "code" { CODE } else { CHAT };
            let mut plain_text: Option<Vec<u32>> = None;
            for &d in &drafts {
                engine.mtp_drafts = if greedy { d } else { 0 };
                engine.mtp_drafts_sampled = if greedy { 0 } else { d };
                let sp = if greedy { SamplingParams::greedy() } else { SamplingParams { temperature: 0.7, top_p: 0.8, top_k: 20, ..SamplingParams::qwen_thinking() } };
                if d > 0 && engine.drafts_for(&sp).is_none_or(|o| o.max_drafts != d) {
                    println!("{mode} {kind}, {d} draft(s): refused (invariant_rows {})", engine.model.backend.invariant_rows());
                    continue;
                }
                let (mut speeds, mut kept, mut drafted, mut ntok) = (Vec::new(), 0usize, 0usize, 0usize);
                let mut same = true;
                for r in 0..runs {
                    let (mut toks, mut secs) = (0usize, 0.0f64);
                    let n_rep = if greedy { 1 } else { seeds };
                    for s in 0..n_rep {
                        let mut p = sp.clone();
                        p.seed = Some(100 * r as u64 + s + 1);
                        let out = engine.generate(&req(msg, p, tokens), &cancel, &mut |_| {}).unwrap();
                        toks += out.output_ids.len();
                        secs += out.decode_seconds;
                        kept += out.accepted;
                        drafted += out.drafted;
                        if greedy {
                            match &plain_text {
                                None if d == 0 => plain_text = Some(out.output_ids.clone()),
                                Some(pt) if *pt != out.output_ids => same = false,
                                _ => {}
                            }
                        }
                    }
                    ntok = toks;
                    // decode_seconds covers tokens after the first
                    speeds.push((toks.saturating_sub(n_rep as usize)) as f64 / secs);
                }
                let check = if greedy && d > 0 { if same { "; text same as plain" } else { "; TEXT DIFFERS FROM PLAIN" } } else { "" };
                let acc = if d > 0 { format!("; {kept}/{drafted} drafts kept ({:.0}%)", 100.0 * kept as f64 / drafted.max(1) as f64) } else { String::new() };
                println!("{mode} {kind}, {d} draft(s): {:.1} tokens/s ({ntok} tokens per run){acc}{check}", median(speeds));
            }
        }
    }
}
