//! Sampled MTP drafting speed through `Engine::generate` on any backend this
//! build has (the same measurement as crates/squatchserve-cuda/examples/sampled.rs):
//!   sampled <model_dir> <code|chat> <temperature> <top_p> <drafts> [tokens] [seeds] [--backend NAME]
//! NAME is auto (the first GPU backend that starts; the default), cpu, cuda,
//! rocm, vulkan or metal. A GPU backend that is asked for and doesn't start is
//! an error, and so is "auto" when no GPU backend starts: the CPU is only
//! measured when asked for by name.
//!
//! Writes whole replies (top-k 20, thinking off) for seeds 1..=seeds (seed 0
//! is a warm-up and is not counted) and prints the writing speed, time to
//! first token and the share of drafts kept. Writing speed is the tokens after
//! the first divided by the time after the first token (`decode_seconds`
//! starts when the first token is out; the first token's time is the
//! time-to-first-token figure). The draft count printed is the one the
//! engine uses (`Engine::drafts_for`); a count the backend can't run is
//! refused. Plain and drafted runs use the same seeds; their replies differ
//! (drafting uses the random numbers differently), so compare averages over
//! several seeds.

use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Engine, GenRequest};
use squatchserve_core::json::Value;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::sampling::SamplingParams;
use squatchserve_core::spec;

const USAGE: &str = "usage: sampled <model_dir> <code|chat> <temperature> <top_p> <drafts> [tokens] [seeds] [--backend auto|cpu|cuda|rocm|vulkan|metal]";

fn fail(msg: &str) -> ! {
    eprintln!("sampled: {msg}");
    std::process::exit(2);
}

fn num<T: std::str::FromStr>(s: &str, what: &str) -> T {
    s.parse().unwrap_or_else(|_| fail(&format!("{what} must be a number, got {s:?}\n{USAGE}")))
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    let backend = match args.iter().position(|a| a == "--backend") {
        Some(i) if i + 1 < args.len() => {
            let b = args.remove(i + 1);
            args.remove(i);
            b
        }
        Some(_) => fail(&format!("--backend needs a name\n{USAGE}")),
        None => match args.iter().position(|a| a.starts_with("--backend=")) {
            Some(i) => args.remove(i)["--backend=".len()..].to_string(),
            None => "auto".into(),
        },
    };
    if !(6..=8).contains(&args.len()) {
        fail(USAGE);
    }
    let dir = std::path::PathBuf::from(&args[1]);
    let kind = args[2].as_str();
    let msg = match kind {
        "code" => "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
        "chat" => "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
        _ => fail(&format!("the kind must be code or chat, got {kind:?}")),
    };
    let temp: f32 = num(&args[3], "temperature");
    let top_p: f32 = num(&args[4], "top_p");
    let drafts: usize = num(&args[5], "drafts");
    let max_tokens: usize = args.get(6).map_or(256, |s| num(s, "tokens"));
    let seeds: u64 = args.get(7).map_or(3, |s| num(s, "seeds"));
    if seeds == 0 || max_tokens < 2 {
        fail("seeds must be at least 1 and tokens at least 2");
    }
    let params = |seed: u64| SamplingParams { temperature: temp, top_p, top_k: 20, seed: Some(seed), ..SamplingParams::qwen_thinking() };
    if let Err(e) = params(0).validate() {
        fail(&format!("{e}\n{USAGE}"));
    }
    if spec::plain_greedy(&params(0)) || !spec::sampled_drafting_ok(&params(0)) {
        fail(&format!("temperature {temp}, top-p {top_p} is not a sampled request this test can draft for (it measures sampled drafting: use a temperature above 0)"));
    }

    // "auto" falls back to the CPU in `backends::create`; here that is an error.
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| fail(&format!("backend {backend}: {e}")));
    if be.name() == "cpu" && backend != "cpu" {
        fail(&format!(
            "no GPU backend started (this build has: {}); use --backend cpu to measure on the CPU",
            squatchserve_server::backends::compiled().join(", ")
        ));
    }
    let info = be.info();
    println!("backend: {} ({}), asked for: {backend}", info.name, info.device);

    let mut engine = Engine::load(&dir, be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap_or_else(|e| fail(&format!("loading {}: {e}", dir.display())));
    engine.mtp_drafts_sampled = drafts;
    let used = engine.drafts_for(&params(0));
    let drafting = match (&used, drafts) {
        (None, 0) => "drafts 0 (plain decoding)".to_string(),
        (Some(o), d) if o.max_drafts == d => {
            if o.adaptive {
                format!("drafts up to {d} per step (adaptive)")
            } else {
                format!("drafts {d} per step")
            }
        }
        (Some(o), d) => fail(&format!("asked for {d} drafts, but the engine would run {} on {}; refusing", o.max_drafts, info.name)),
        (None, d) => fail(&format!(
            "asked for {d} drafts, but the engine would not draft (model has an MTP head: {}; dumping: {}; {} allows at most {})",
            engine.model.mtp.is_some(),
            engine.model.dumping(),
            info.name,
            engine.model.backend.invariant_rows().saturating_sub(1).min(spec::MAX_DRAFTS)
        )),
    };

    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (mut toks, mut after_first, mut secs, mut ttft, mut kept, mut drafted) = (0usize, 0usize, 0.0f64, 0.0f64, 0usize, 0usize);
    for seed in 0..=seeds {
        let req = GenRequest {
            messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
            tools: None,
            chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
            sampling: Some(params(seed)),
            max_tokens,
            stop: vec![],
        };
        let r = engine.generate(&req, &cancel, &mut |_| {}).unwrap_or_else(|e| fail(&format!("generate: {e}")));
        if seed == 0 {
            continue; // warm-up, not counted
        }
        toks += r.output_ids.len();
        // decode_seconds is the time after the first token, so count the tokens after it
        after_first += r.output_ids.len().saturating_sub(1);
        secs += r.decode_seconds;
        ttft += r.ttft;
        kept += r.accepted;
        drafted += r.drafted;
    }
    let speed = if secs > 0.0 { format!("{:.1} tokens/s", after_first as f64 / secs) } else { "no writing time to measure".to_string() };
    println!(
        "{kind}, temperature {temp}, top-p {top_p}, top-k 20, {drafting}: {toks} tokens over {seeds} replies, {speed} (over the {after_first} tokens after each reply's first), first token after {:.2} s{}",
        ttft / seeds as f64,
        if drafts > 0 { format!("; {kept}/{drafted} drafts kept ({:.0}%)", 100.0 * kept as f64 / drafted.max(1) as f64) } else { String::new() }
    );
}
