//! Baseline speed on CUDA: a short prompt and a 2,048-token prompt.
//!   cargo run --release -p squatchserve-cuda --example bench -- <model_dir> [decode_tokens]
//!   SQUATCHSERVE_WEIGHTS=fp8 converts a bf16 checkpoint at load (default: as stored).
//! Prints time to first token, generation speed and where the time goes.

use squatchserve_core::chat::{self, ChatOptions, ReasoningEffort};
use squatchserve_core::json::Value;
use squatchserve_core::model::{LoadOptions, Model, Timings};
use squatchserve_core::sampling::argmax;
use squatchserve_core::tokenizer::Tokenizer;
use std::sync::Arc;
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
    // drop words until it fits exactly (the chat scaffolding stays intact)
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

fn run(model: &Model, ids: &[u32], decode: usize, label: &str) {
    let be = model.backend.clone();
    let mut st = model.new_state(ids.len() + decode + 1).unwrap();
    be.synchronize().unwrap();
    let t0 = Instant::now();
    let mut logits = model.forward(&mut st, ids, None).unwrap();
    let ttft = t0.elapsed().as_secs_f64();
    // decode without timing hooks (true speed)
    let t1 = Instant::now();
    for _ in 0..decode {
        let next = argmax(&logits);
        logits = model.forward(&mut st, &[next], None).unwrap();
    }
    be.synchronize().unwrap();
    let dt = t1.elapsed().as_secs_f64();
    // a few more steps with timing hooks, for the breakdown
    let mut tm = Timings::default();
    let steps = 16;
    let t2 = Instant::now();
    for _ in 0..steps {
        let next = argmax(&logits);
        logits = model.forward(&mut st, &[next], Some(&mut tm)).unwrap();
    }
    let timed = t2.elapsed().as_secs_f64();
    // and the prompt once more with hooks (fresh state), for the prompt breakdown
    let mut st2 = model.new_state(ids.len() + 1).unwrap();
    let mut tp = Timings::default();
    let t3 = Instant::now();
    model.forward(&mut st2, ids, Some(&mut tp)).unwrap();
    let prompt_timed = t3.elapsed().as_secs_f64();
    println!("== {label}: {} prompt tokens", ids.len());
    println!("time to first token: {ttft:.2} s ({:.0} prompt tokens/s)", ids.len() as f64 / ttft);
    println!("generation: {decode} tokens in {dt:.2} s = {:.2} tokens/s ({:.1} ms per token)", decode as f64 / dt, 1000.0 * dt / decode as f64);
    let show = |name: &str, t: &Timings, total: f64, per: f64| {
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
        println!("where the time goes, {name} (measured with a sync after each part; {:.1} ms {}):", 1000.0 * total / per, if per > 1.0 { "per token" } else { "total" });
        for (n, v) in parts {
            println!("  {n:<30} {:>8.2} ms  {:>5.1}%", 1000.0 * v / per, 100.0 * v / total);
        }
        let other = (total - t.total()).max(0.0);
        println!("  {:<30} {:>8.2} ms  {:>5.1}%", "other (host side)", 1000.0 * other / per, 100.0 * other / total);
    };
    show("generating", &tm, timed, steps as f64);
    show("reading the prompt", &tp, prompt_timed, 1.0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let decode: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let t = Instant::now();
    // SQUATCHSERVE_WEIGHTS (bf16, fp8, q8, q4), as the server reads it: how a
    // bf16 checkpoint's matrices are kept. Unset: as stored (bf16).
    let weights = match std::env::var("SQUATCHSERVE_WEIGHTS") {
        Ok(v) if !v.trim().is_empty() => squatchserve_core::model::WeightFormat::parse(&v).expect("SQUATCHSERVE_WEIGHTS must be bf16, fp8, q8 or q4"),
        _ => squatchserve_core::model::WeightFormat::Bf16,
    };
    let model = Model::load(&dir, be.clone(), &LoadOptions { load_mtp: false, weights, ..Default::default() }).unwrap();
    println!("model loaded in {:.1} s ({:.1} min)", t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() / 60.0);
    let info = squatchserve_core::backend::Backend::info(be.as_ref());
    println!("device: {} ({:.1} GB free of {:.1} GB after loading)", info.device, info.memory_free.unwrap_or(0) as f64 / 1e9, info.memory_total.unwrap_or(0) as f64 / 1e9);
    let tok = Tokenizer::from_dir(&dir).unwrap();
    // warm-up (kernel JIT, cuBLAS heuristics)
    run(&model, &prompt_ids(&tok, "Hello"), 4, "warm-up");
    let short = prompt_ids(&tok, "Write a short paragraph about why the sky looks blue.");
    run(&model, &short, decode, "short prompt");
    let long = long_prompt(&tok, 2048);
    run(&model, &long, decode, "2,048-token prompt");
}
