//! 4-bit vs FP8: how far the MLX 4-bit model is from our FP8 path.
//!
//! Both models read the shared reference conversations
//! (`tests/reference/reference.json`) teacher-forced on the reference's own
//! output, so they see exactly the same tokens at every step.
//!
//!   1. FP8 run, saving every step's logits:
//!      quantcheck <FP8 dir> <logits file>
//!   2. 4-bit run, comparing with them:
//!      quantcheck <MLX dir> <logits file> compare
//!
//! Reported per prompt and overall: top-1 agreement, KL(FP8 ‖ 4-bit) in nats,
//! and the perplexity of the reference text under each model.

// The Metal backend exists only on macOS; elsewhere this example is a stub
// (so `cargo build --workspace --all-targets` works on every machine).
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("this example needs macOS (the Metal backend)");
}

#[cfg(target_os = "macos")]
fn main() {
    mac::main()
}

#[cfg(target_os = "macos")]
mod mac {
use squatchserve_core::engine::Engine;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::reference::{reference_dir, Reference};
use squatchserve_core::sampling::argmax;
use std::io::{Read, Write};
use std::sync::Arc;

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = l.iter().map(|&x| (x as f64 - m).exp()).sum();
    let lse = m + s.ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let path = std::path::PathBuf::from(&args[2]);
    let compare = args.get(3).map(|s| s == "compare").unwrap_or(false);
    let backend = Arc::new(squatchserve_metal::MetalBackend::new().expect("Metal GPU"));
    let mut engine = Engine::load(&dir, backend, &LoadOptions { load_mtp: false, ..Default::default() }).expect("load");
    engine.prefill_chunk = 1000;
    let r = Reference::load(&reference_dir()).expect("reference");
    let vocab = engine.model.cfg.vocab_size;
    let mut out = if compare { None } else { Some(std::fs::File::create(&path).expect("logits file")) };
    let mut inp = if compare { Some(std::io::BufReader::new(std::fs::File::open(&path).expect("logits file"))) } else { None };
    let (mut agree_all, mut steps_all, mut kl_all, mut nll_a_all, mut nll_b_all) = (0usize, 0usize, 0f64, 0f64, 0f64);
    let mut kl_max = 0f64;
    println!("prompt         steps  top-1 agree  mean KL   max KL   ppl FP8  ppl 4-bit");
    for p in &r.prompts {
        let mut st = engine.model.new_state(p.prompt_ids.len() + p.output_ids.len() + 8).unwrap();
        let mut logits = engine.prefill(&mut st, &p.prompt_ids, None).unwrap();
        let (mut agree, mut kl_sum, mut kl_m, mut nll_a, mut nll_b) = (0usize, 0f64, 0f64, 0f64, 0f64);
        for (s, &want) in p.output_ids.iter().enumerate() {
            if let Some(f) = out.as_mut() {
                let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&bytes).unwrap();
            }
            if let Some(f) = inp.as_mut() {
                let mut raw = vec![0u8; vocab * 4];
                f.read_exact(&mut raw).expect("logits file too short (run the FP8 pass first)");
                let ref_logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if argmax(&ref_logits) == argmax(&logits) {
                    agree += 1;
                }
                let (lp, lq) = (log_softmax(&ref_logits), log_softmax(&logits));
                let kl: f64 = lp.iter().zip(&lq).map(|(&a, &b)| if a > -40.0 { a.exp() * (a - b) } else { 0.0 }).sum();
                kl_sum += kl;
                kl_m = kl_m.max(kl);
                nll_a -= lp[want as usize];
                nll_b -= lq[want as usize];
            }
            if s + 1 < p.output_ids.len() {
                logits = engine.model.forward(&mut st, &[want], None).unwrap();
            }
        }
        let n = p.output_ids.len();
        if compare {
            println!(
                "{:<14} {:>5}  {:>6.1}%     {:>7.4}  {:>7.3}  {:>7.3}  {:>8.3}",
                p.id,
                n,
                100.0 * agree as f64 / n as f64,
                kl_sum / n as f64,
                kl_m,
                (nll_a / n as f64).exp(),
                (nll_b / n as f64).exp()
            );
            agree_all += agree;
            kl_all += kl_sum;
            kl_max = kl_max.max(kl_m);
            nll_a_all += nll_a;
            nll_b_all += nll_b;
        }
        steps_all += n;
    }
    if compare {
        let n = steps_all as f64;
        println!(
            "ALL            {:>5}  {:>6.1}%     {:>7.4}  {:>7.3}  {:>7.3}  {:>8.3}",
            steps_all,
            100.0 * agree_all as f64 / n,
            kl_all / n,
            kl_max,
            (nll_a_all / n).exp(),
            (nll_b_all / n).exp()
        );
    } else {
        println!("saved {steps_all} steps of logits to {}", path.display());
    }
}
}
