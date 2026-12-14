//! Sampled MTP drafting speed through `Engine::generate` on any backend this
//! build has (a copy of crates/squatchserve-cuda/examples/sampled.rs):
//!   sampled <model_dir> <code|chat> <temperature> <top_p> <drafts> [tokens] [seeds] [--backend rocm|vulkan]
//! Writes whole replies (top-k 20, thinking off) for seeds 1..=seeds (seed 0
//! is a warm-up) and prints the writing speed, time to first token and the
//! share of drafts kept. Plain and drafted runs use the same seeds; their
//! replies differ, so compare averages over several seeds.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Engine, GenRequest};
use squatchserve_core::json::Value;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::sampling::SamplingParams;

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    let backend = match args.iter().position(|a| a == "--backend") {
        Some(i) if i + 1 < args.len() => {
            let b = args.remove(i + 1);
            args.remove(i);
            b
        }
        _ => "auto".into(),
    };
    if args.len() < 6 {
        eprintln!("usage: sampled <model_dir> <code|chat> <temperature> <top_p> <drafts> [tokens] [seeds] [--backend rocm|vulkan]");
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&args[1]);
    let kind = args[2].as_str();
    let msg = match kind {
        "code" => "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
        _ => "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
    };
    let temp: f32 = args[3].parse().expect("temperature");
    let top_p: f32 = args[4].parse().expect("top_p");
    let drafts: usize = args[5].parse().expect("drafts");
    let max_tokens: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(256);
    let seeds: u64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(3);
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    engine.mtp_drafts_sampled = drafts;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (mut toks, mut secs, mut ttft, mut kept, mut drafted) = (0usize, 0.0f64, 0.0f64, 0usize, 0usize);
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
        kept += r.accepted;
        drafted += r.drafted;
    }
    println!(
        "{backend} {kind}, temperature {temp}, top-p {top_p}, top-k 20, drafts {drafts}: {toks} tokens over {seeds} replies, {:.1} tokens/s, first token after {:.2} s; {kept}/{drafted} drafts kept ({:.0}%)",
        toks as f64 / secs,
        ttft / seeds as f64,
        100.0 * kept as f64 / drafted.max(1) as f64
    );
}
