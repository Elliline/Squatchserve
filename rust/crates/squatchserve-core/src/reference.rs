//! The shared correctness suite (`rust/tests/reference`).
//!
//! Every backend crate runs this same suite against the same reference, so
//! Halo (ROCm, Vulkan), Sparky (CUDA) and the Studio (Metal) all check their
//! layers the same way. The reference was made with the Python SquatchServe
//! worker on Sparky (see `tests/reference/make_reference.py`).
//!
//! What it checks:
//!  1. Tokenizer: every string in `tokenizer_cases`, id for id, with and
//!     without control tokens allowed.
//!  2. Chat format: each prompt's token ids equal the reference's.
//!  3. Greedy choices, step by step: the model is fed the reference's own
//!     output one token at a time ("teacher forcing"), and at every step our
//!     top choice is compared with the reference's. A different choice where
//!     the reference's own top two logits were within `TIE_BAND` is a tie
//!     (rounding noise decides it, in the reference too); anywhere else it is
//!     a mismatch and the suite fails.
//!  4. The full greedy text, generated freely, compared word for word.
//!  5. Logits for the first `logit_steps` tokens: our values at the
//!     reference's top 64 ids, as the largest and typical difference.
//!
//! Run it with the model folder in `SQUATCHSERVE_MODEL_DIR` (the official
//! Qwen/Qwen4-35B-A3B-FP8 checkpoint). Set `SQUATCHSERVE_SUITE_OUT` to a
//! folder to also save our logits for the float64 rounding-noise check.

use crate::backend::Backend;
use crate::chat::{ChatOptions, ReasoningEffort};
use crate::engine::{Engine, GenRequest};
use crate::error::{Error, Result};
use crate::json::{self, Value};
use crate::model::LoadOptions;
use crate::sampling::{argmax, SamplingParams};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// `rust/tests/reference`, found from this crate's folder.
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference")
}

pub struct RefPrompt {
    pub id: String,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub effort: ReasoningEffort,
    pub prompt_ids: Vec<u32>,
    pub output_ids: Vec<u32>,
    pub text: String,
    /// per step: (top ids, top logits)
    pub steps: Vec<(Vec<u32>, Vec<f32>)>,
}

pub struct Reference {
    pub prompts: Vec<RefPrompt>,
    pub tokenizer_cases: Vec<(String, Vec<u32>, Vec<u32>)>,
    pub logit_steps: usize,
    pub made_with: String,
}

fn ids(v: Option<&Value>) -> Result<Vec<u32>> {
    v.and_then(Value::as_array)
        .ok_or_else(|| Error::invalid("reference.json: missing id list"))?
        .iter()
        .map(|x| x.as_i64().map(|i| i as u32).ok_or_else(|| Error::invalid("reference.json: bad id")))
        .collect()
}

impl Reference {
    pub fn load(dir: &Path) -> Result<Reference> {
        let text = std::fs::read_to_string(dir.join("reference.json"))?;
        let r = json::parse(&text).map_err(|e| Error::invalid(format!("reference.json: {e}")))?;
        let mut prompts = Vec::new();
        for p in r.get("prompts").and_then(Value::as_array).ok_or_else(|| Error::invalid("no prompts"))? {
            let mut steps = Vec::new();
            for s in p.get("steps").and_then(Value::as_array).unwrap_or(&vec![]) {
                let logits = s
                    .get("top_logits")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Error::invalid("no top_logits"))?
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN) as f32)
                    .collect();
                steps.push((ids(s.get("top_ids"))?, logits));
            }
            prompts.push(RefPrompt {
                id: p.get("id").and_then(Value::as_str).unwrap_or("?").to_string(),
                messages: p.get("messages").and_then(Value::as_array).cloned().unwrap_or_default(),
                tools: p.get("tools").and_then(Value::as_array).cloned(),
                effort: ReasoningEffort::parse(p.get("reasoning_effort").and_then(Value::as_str).unwrap_or(""))?,
                prompt_ids: ids(p.get("prompt_ids"))?,
                output_ids: ids(p.get("output_ids"))?,
                text: p.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                steps,
            });
        }
        let mut tokenizer_cases = Vec::new();
        for c in r.get("tokenizer_cases").and_then(Value::as_array).unwrap_or(&vec![]) {
            tokenizer_cases.push((
                c.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                ids(c.get("plain"))?,
                ids(c.get("special"))?,
            ));
        }
        let made_with = r.get("made_with").map(json::to_string).unwrap_or_default();
        Ok(Reference {
            prompts,
            tokenizer_cases,
            logit_steps: r.get("logit_steps").and_then(Value::as_i64).unwrap_or(20) as usize,
            made_with,
        })
    }
}

/// Logit gap (reference's chosen token minus ours, in the reference's own
/// logits) at or below which a different greedy choice counts as a tie
/// rather than a mismatch.
///
/// Measured, not guessed. The same PyTorch reference run with other equally
/// valid kernels (transformers' eager attention and eager expert loop
/// instead of sdpa and grouped_mm):
///   - changes its own greedy choice at steps where its margin was 0.0,
///     0.375, 0.625 and 0.875 (4 of 5 prompts);
///   - moves the gap between its top token and the next candidates by a
///     median of 0.94 and 2.27 at the 95th percentile (largest 2.88).
/// 2.5 is just above that 95th percentile. Bugs are far outside it (the one
/// DeltaNet bug found while building this moved logits by 37).
pub const TIE_BAND: f32 = 2.5;

/// Largest |ours - reference| logit difference accepted. The reference
/// moves its own first-step logits by up to 3.5 between kernel choices.
pub const LOGIT_BOUND: f32 = 5.0;

#[derive(Debug, Default, Clone)]
pub struct PromptResult {
    pub id: String,
    pub prompt_ids_match: bool,
    /// Teacher-forced steps (our top choice given the reference's prefix).
    pub steps: usize,
    pub steps_matched: usize,
    /// Steps where we chose differently but the reference's own top two were
    /// within TIE_BAND: (step, reference's margin).
    pub ties: Vec<(usize, f32)>,
    /// Steps where we chose differently and the reference was clear.
    pub mismatches: Vec<(usize, f32)>,
    /// Free-running greedy text.
    pub our_text: String,
    pub text_match: bool,
    /// First token where the free-running text differs (None = identical).
    pub text_diverges_at: Option<usize>,
    /// Largest |ours - reference| over the reference's top-64 logits, first `logit_steps` steps.
    pub max_logit_diff: f32,
    /// Mean of the same differences.
    pub mean_logit_diff: f32,
    /// Smallest gap between the reference's top two logits in the first `logit_steps` steps.
    pub min_top2_gap: f32,
    pub seconds: f64,
}

#[derive(Debug, Default)]
pub struct SuiteReport {
    pub backend: String,
    pub tokenizer_cases: usize,
    pub tokenizer_failures: Vec<String>,
    pub prompts: Vec<PromptResult>,
    pub load_seconds: f64,
}

impl SuiteReport {
    /// Everything exact: tokenizer, prompt ids, every greedy step, every text.
    pub fn exact(&self) -> bool {
        self.passed() && self.prompts.iter().all(|p| p.text_match && p.ties.is_empty())
    }

    /// Tokenizer and prompt ids exact, no greedy step that disagrees with a
    /// clear reference choice, logits within rounding noise. Steps where the
    /// reference itself was tied may go either way.
    pub fn passed(&self) -> bool {
        self.tokenizer_failures.is_empty()
            && !self.prompts.is_empty()
            && self.prompts.iter().all(|p| {
                p.prompt_ids_match
                    && p.mismatches.is_empty()
                    && p.max_logit_diff <= LOGIT_BOUND
                    // ties are rare: a backend that is "tied" on many steps is drifting
                    && p.ties.len() <= (p.steps / 10).max(2)
            })
    }

    pub fn summary(&self) -> String {
        let mut s = format!(
            "backend {}: model loaded in {:.1} s\ntokenizer: {}/{} cases match\n",
            self.backend,
            self.load_seconds,
            self.tokenizer_cases - self.tokenizer_failures.len(),
            self.tokenizer_cases
        );
        for f in &self.tokenizer_failures {
            s.push_str(&format!("  MISMATCH {f}\n"));
        }
        s.push_str("prompt         ids  greedy steps  ties  wrong  full text           max|dlogit| mean|dlogit|  seconds\n");
        for p in &self.prompts {
            let text = match p.text_diverges_at {
                None => "same".to_string(),
                Some(k) => format!("same to token {k}"),
            };
            s.push_str(&format!(
                "{:<14} {:<4} {:>5}/{:<5} {:>5} {:>6}  {:<18} {:>11.4} {:>12.4} {:>8.1}\n",
                p.id,
                if p.prompt_ids_match { "ok" } else { "DIFF" },
                p.steps_matched,
                p.steps,
                p.ties.len(),
                p.mismatches.len(),
                text,
                p.max_logit_diff,
                p.mean_logit_diff,
                p.seconds
            ));
            for (k, m) in &p.ties {
                s.push_str(&format!("    step {k}: tie (the reference's own margin was {m:.3})\n"));
            }
            for (k, m) in &p.mismatches {
                s.push_str(&format!("    step {k}: MISMATCH (the reference's margin was {m:.3})\n"));
            }
        }
        s.push_str(if self.exact() {
            "RESULT: PASS (exact: every step and every text word for word)\n"
        } else if self.passed() {
            "RESULT: PASS (every clear step matches; differences only where the reference itself was tied)\n"
        } else {
            "RESULT: FAIL\n"
        });
        s
    }
}

/// Run the whole suite on one backend.
pub fn run_suite(backend: Arc<dyn Backend>, model_dir: &Path, out_dir: Option<&Path>, log: &mut dyn Write) -> Result<SuiteReport> {
    let reference = Reference::load(&reference_dir())?;
    let name = backend.name().to_string();
    let _ = writeln!(log, "loading the model on {name} ...");
    // SQUATCHSERVE_SUITE_WEIGHTS=fp8 measures a lossy weight format (it is
    // expected to fail; the suite's rule is for the exact default)
    let weights = match std::env::var("SQUATCHSERVE_SUITE_WEIGHTS") {
        Ok(v) => crate::model::WeightFormat::parse(&v).ok_or_else(|| Error::invalid(format!("SQUATCHSERVE_SUITE_WEIGHTS: unknown format {v:?}")))?,
        Err(_) => crate::model::WeightFormat::Bf16,
    };
    let mut engine = Engine::load(model_dir, backend, &LoadOptions { load_mtp: false, weights, ..Default::default() })?;
    // Read prompts in 1,000-token pieces (edges don't line up with the
    // indexer's 4-token groups), so chunked prompt reading is checked too.
    engine.prefill_chunk = 1000;
    let mut report = SuiteReport { backend: name.clone(), load_seconds: engine.model.load_seconds, ..Default::default() };
    let _ = writeln!(log, "loaded in {:.1} s", engine.model.load_seconds);
    // SQUATCHSERVE_SUITE_STEPS limits the teacher-forced steps (the float64 check uses 20)
    let step_limit: Option<usize> = std::env::var("SQUATCHSERVE_SUITE_STEPS").ok().and_then(|s| s.parse().ok());
    let free_running = step_limit.is_none();

    // 1. tokenizer
    for (text, plain, special) in &reference.tokenizer_cases {
        report.tokenizer_cases += 1;
        let a = engine.tokenizer.encode(text, false);
        let b = engine.tokenizer.encode(text, true);
        if &a != plain || &b != special {
            report.tokenizer_failures.push(format!("{text:?}: plain {a:?} vs {plain:?}; special {b:?} vs {special:?}"));
        }
    }

    let mut logit_file = match out_dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            Some(std::fs::File::create(d.join(format!("{name}-logits.bin")))?)
        }
        None => None,
    };

    for p in &reference.prompts {
        let t0 = Instant::now();
        let req = GenRequest {
            messages: p.messages.clone(),
            tools: p.tools.clone(),
            chat: ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() },
            sampling: Some(SamplingParams::greedy()),
            max_tokens: p.output_ids.len(),
            stop: vec![],
        };
        let (ids, _) = engine.prompt_ids(&req)?;
        let mut r = PromptResult { id: p.id.clone(), prompt_ids_match: ids == p.prompt_ids, min_top2_gap: f32::INFINITY, ..Default::default() };

        // 2. teacher-forced: our choice at every step, given the reference's prefix
        let steps = step_limit.unwrap_or(usize::MAX).min(p.output_ids.len());
        // start small: the caches must grow while reading the prompt and generating
        let mut st = engine.model.new_state(64)?;
        let mut logits = engine.prefill(&mut st, &p.prompt_ids, None)?;
        let (mut sum, mut cnt) = (0f64, 0usize);
        for (s, &want) in p.output_ids.iter().enumerate().take(steps) {
            let got = argmax(&logits);
            if got == want {
                r.steps_matched += 1;
            } else {
                // how much did the reference prefer its token over ours?
                let margin = p.steps.get(s).map(|(tids, tl)| match tids.iter().position(|&t| t == got) {
                    Some(k) => tl[0] - tl[k],
                    None => f32::INFINITY,
                });
                match margin {
                    Some(m) if m <= TIE_BAND => r.ties.push((s, m)),
                    Some(m) => r.mismatches.push((s, m)),
                    None => r.mismatches.push((s, f32::NAN)),
                }
            }
            if let Some((top_ids, top_logits)) = p.steps.get(s) {
                for (&tid, &tl) in top_ids.iter().zip(top_logits) {
                    let d = (logits[tid as usize] - tl).abs();
                    r.max_logit_diff = r.max_logit_diff.max(d);
                    sum += d as f64;
                    cnt += 1;
                }
                if top_logits.len() > 1 {
                    r.min_top2_gap = r.min_top2_gap.min(top_logits[0] - top_logits[1]);
                }
                if s < reference.logit_steps {
                    if let Some(f) = logit_file.as_mut() {
                        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f.write_all(&bytes)?;
                    }
                }
            }
            r.steps = s + 1;
            if s + 1 < steps {
                logits = engine.model.forward(&mut st, &[want], None)?;
            }
        }
        // pad the logits file to logit_steps rows per prompt, like the reference file
        if let Some(f) = logit_file.as_mut() {
            for _ in p.steps.len().min(steps).min(reference.logit_steps)..reference.logit_steps {
                f.write_all(&vec![0u8; 4 * engine.model.cfg.vocab_size])?;
            }
        }
        r.mean_logit_diff = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };

        // 3. free-running greedy text, word for word
        if free_running {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let res = engine.generate(&req, &cancel, &mut |_| {})?;
            r.our_text = engine.tokenizer.decode(&res.output_ids);
            r.text_match = r.our_text == p.text;
            r.text_diverges_at = res.output_ids.iter().zip(&p.output_ids).position(|(a, b)| a != b).or(
                if res.output_ids.len() != p.output_ids.len() { Some(res.output_ids.len().min(p.output_ids.len())) } else { None },
            );
        }
        r.seconds = t0.elapsed().as_secs_f64();
        let _ = writeln!(
            log,
            "{}: ids {} | steps {}/{} matched, {} ties, {} mismatches | text {} | max|dlogit| {:.4} ({:.1} s)",
            p.id,
            if r.prompt_ids_match { "ok" } else { "DIFF" },
            r.steps_matched,
            r.steps,
            r.ties.len(),
            r.mismatches.len(),
            match (free_running, r.text_diverges_at) {
                (false, _) => "not run".to_string(),
                (true, None) => "same".to_string(),
                (true, Some(k)) => format!("same to token {k}"),
            },
            r.max_logit_diff,
            r.seconds
        );
        report.prompts.push(r);
    }
    Ok(report)
}
