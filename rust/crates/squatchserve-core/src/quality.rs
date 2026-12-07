//! How much a lossy weight format (fp8, q8, q4) changes the model, measured
//! against the exact model on the same backend, on fixed text:
//!
//! - **perplexity** on a plain-text passage and a code passage
//!   (`rust/tests/quality/prose.txt`, `code.txt`), scored like
//!   llama.cpp's `llama-perplexity`: the text is cut into chunks of `N_CTX`
//!   tokens, each read from an empty cache, and only the second half of each
//!   chunk is scored (so every scored token has at least `N_CTX / 2` tokens
//!   of context);
//! - **KL divergence** of the format's next-token distribution from the
//!   exact model's, averaged over the scored positions (natural log);
//! - **top-1 agreement**: how often the format's most likely next token is
//!   the exact model's;
//! - **fact answers**: the reference prompts' short answers (Paris, 391,
//!   ...), generated greedily.
//!
//! The same numbers for llama.cpp's Q4_K_M come from its own logits:
//! `llama-perplexity --kl-divergence-base FILE` writes the tokens and every
//! scored position's log-probabilities (compressed to 16 bits) to FILE;
//! `LlamaLogits::read` loads it, and the chunks are then taken from that
//! file, so both models see exactly the same tokens.
//!
//! Backend-independent: any backend runs it (see the ROCm and Vulkan tests).

use sha2::{Digest, Sha256};
use crate::engine::{Engine, GenRequest};
use crate::error::{Error, Result};
use crate::json::Value;
use crate::model::{LoadOptions, Model, WeightFormat};
use crate::sampling::SamplingParams;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Tokens per chunk (llama-perplexity `-c`).
pub const N_CTX: usize = 1024;

/// The fixed texts: (name, file in `rust/tests/quality`).
pub const TEXTS: [(&str, &str); 2] = [("prose", "prose.txt"), ("code", "code.txt")];

/// Reference prompts with a short factual answer, and strings the answer
/// must contain (all of them).
pub const FACTS: [(&str, &[&str]); 5] =
    [("capital", &["Paris"]), ("maths", &["391"]), ("thinking-low", &["7", "13"]), ("long-context", &["4,217"]), ("code", &["def "])];

pub fn quality_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/quality")
}

/// Cut a token list into whole chunks of `n_ctx` (a shorter tail is dropped,
/// as llama-perplexity does).
pub fn chunks(tokens: &[u32], n_ctx: usize) -> Vec<Vec<u32>> {
    tokens.chunks_exact(n_ctx).map(|c| c.to_vec()).collect()
}

/// A file written by `llama-perplexity --kl-divergence-base`: "_logits_",
/// n_ctx, n_vocab, n_chunk (i32 each), the tokens (i32, n_chunk · n_ctx), then
/// for each chunk and each scored position (n_ctx - 1 - n_ctx/2 of them) a
/// row of 2·⌈n_vocab/2⌉ + 4 u16: two f32 (scale, min_log_prob) and one u16
/// q per token, log p = min_log_prob + scale · q (q = 0: at most min_log_prob,
/// which is the largest logit minus 16 at the lowest).
pub struct LlamaLogits {
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub chunks: Vec<Vec<u32>>,
    rows: Vec<u16>,
}

impl LlamaLogits {
    pub fn read(path: &Path) -> Result<LlamaLogits> {
        let data = std::fs::read(path)?;
        let i32_at = |o: usize| -> Result<i32> {
            data.get(o..o + 4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| Error::invalid("llama logits file: too short"))
        };
        if data.get(..8) != Some(b"_logits_".as_slice()) {
            return Err(Error::invalid("llama logits file: bad magic"));
        }
        let (n_ctx, n_vocab, n_chunk) = (i32_at(8)?, i32_at(12)?, i32_at(16)?);
        if n_ctx < 4 || n_vocab < 2 || n_chunk < 1 || n_ctx > 1 << 20 || n_vocab > 1 << 24 || n_chunk > 1 << 16 {
            return Err(Error::invalid("llama logits file: implausible header"));
        }
        let (n_ctx, n_vocab, n_chunk) = (n_ctx as usize, n_vocab as usize, n_chunk as usize);
        let tok_end = 20 + 4 * n_ctx * n_chunk;
        let nv = 2 * n_vocab.div_ceil(2) + 4;
        let rows_per_chunk = n_ctx - 1 - n_ctx / 2;
        let want = tok_end + 2 * nv * rows_per_chunk * n_chunk;
        if data.len() != want {
            return Err(Error::invalid(format!("llama logits file: {} bytes, expected {want}", data.len())));
        }
        let mut toks = Vec::with_capacity(n_ctx * n_chunk);
        for i in 0..n_ctx * n_chunk {
            let t = i32_at(20 + 4 * i)?;
            if t < 0 || t as usize >= n_vocab {
                return Err(Error::invalid("llama logits file: token out of range"));
            }
            toks.push(t as u32);
        }
        let rows = data[tok_end..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        Ok(LlamaLogits { n_ctx, n_vocab, chunks: chunks(&toks, n_ctx), rows })
    }

    /// Log-probabilities at scored position `i` (0-based from n_ctx/2) of `chunk`.
    pub fn log_probs(&self, chunk: usize, i: usize) -> Vec<f32> {
        let nv = 2 * self.n_vocab.div_ceil(2) + 4;
        let rows_per_chunk = self.n_ctx - 1 - self.n_ctx / 2;
        let r = &self.rows[(chunk * rows_per_chunk + i) * nv..][..nv];
        let scale = f32::from_bits(r[0] as u32 | (r[1] as u32) << 16);
        let min_lp = f32::from_bits(r[2] as u32 | (r[3] as u32) << 16);
        r[4..4 + self.n_vocab].iter().map(|&q| min_lp + scale * q as f32).collect()
    }
}

/// log-softmax of one row of logits (sums in f64).
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    logits.iter().map(|&l| (l as f64 - lse) as f32).collect()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// The scored positions' log-probabilities of one chunk: rows for positions
/// n_ctx/2 .. n_ctx-2 (each predicting the next token).
pub fn chunk_log_probs(model: &Model, chunk: &[u32]) -> Result<Vec<Vec<f32>>> {
    let n = chunk.len();
    let vocab = model.cfg.vocab_size;
    let mut st = model.new_state(n + 8)?;
    let logits = model.forward_all_logits(&mut st, chunk)?;
    if logits.len() != n * vocab {
        return Err(Error::invalid("quality: the model returned the wrong number of logits"));
    }
    Ok((n / 2..n - 1).map(|p| log_softmax(&logits[p * vocab..(p + 1) * vocab])).collect())
}

/// Scores of one model on one text.
#[derive(Clone, Debug, Default)]
pub struct TextScore {
    pub text: String,
    pub scored: usize,
    pub ppl: f64,
    /// mean KL(exact || this), nats; 0 for the exact model itself
    pub kl: f64,
    /// share of positions whose top token is the exact model's
    pub top1: f64,
    /// SHA-256 (first 16 hex digits) of the chunks' tokens: baselines are
    /// only comparable on the same tokens (llama.cpp's or our tokenizer's)
    pub tokens: String,
}

/// Perplexity, KL and top-1 of `lp` (one row per scored position, all
/// chunks in order) against the exact rows `exact`, with targets `chunks`.
pub fn score_rows(text: &str, chunks: &[Vec<u32>], exact: &[Vec<f32>], lp: &mut dyn FnMut(usize, usize) -> Vec<f32>) -> TextScore {
    let mut nll = 0f64;
    let mut kl = 0f64;
    let mut same = 0usize;
    let mut n = 0usize;
    for (c, ch) in chunks.iter().enumerate() {
        let first = ch.len() / 2;
        for i in 0..ch.len() - 1 - first {
            let row = lp(c, i);
            let e = &exact[n];
            nll -= row[ch[first + i + 1] as usize] as f64;
            kl += e.iter().zip(&row).map(|(&a, &b)| if a > -80.0 { (a as f64).exp() * (a as f64 - b as f64) } else { 0.0 }).sum::<f64>();
            same += (argmax(e) == argmax(&row)) as usize;
            n += 1;
        }
    }
    let n_f = n.max(1) as f64;
    let mut h = Sha256::new();
    for ch in chunks {
        h.update((ch.len() as u64).to_le_bytes());
        ch.iter().for_each(|t| h.update(t.to_le_bytes()));
    }
    let tokens: String = h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
    TextScore { text: text.into(), scored: n, ppl: (nll / n_f).exp(), kl: kl / n_f, top1: same as f64 / n_f, tokens }
}

/// One model's results.
#[derive(Clone, Debug, Default)]
pub struct ModeReport {
    pub mode: String,
    pub texts: Vec<TextScore>,
    /// (prompt id, answer contains the fact, answer text)
    pub facts: Vec<(String, bool, String)>,
    pub load_seconds: f64,
}

impl ModeReport {
    pub fn facts_ok(&self) -> usize {
        self.facts.iter().filter(|f| f.1).count()
    }

    pub fn text(&self, name: &str) -> Option<&TextScore> {
        self.texts.iter().find(|t| t.text == name)
    }

    pub fn to_json(&self) -> Value {
        let mut texts = Value::obj(Vec::<(String, Value)>::new());
        for t in &self.texts {
            texts.set(&t.text, Value::obj([("ppl", Value::float(t.ppl)), ("kl", Value::float(t.kl)), ("top1", Value::float(t.top1)), ("scored", Value::int(t.scored as i64)), ("tokens", Value::str(t.tokens.clone()))]));
        }
        Value::obj([("texts", texts), ("facts", Value::int(self.facts_ok() as i64)), ("facts_of", Value::int(self.facts.len() as i64))])
    }
}

/// The fixed texts, chunked: from llama.cpp logits files when given
/// (`<dir>/q4km-<name>.kld`; then the tokens are llama.cpp's), else our tokenizer.
pub struct Texts {
    pub names: Vec<String>,
    pub chunks: Vec<Vec<Vec<u32>>>,
    pub llama: Vec<Option<LlamaLogits>>,
}

impl Texts {
    pub fn load(engine: &Engine, llama_dir: Option<&Path>) -> Result<Texts> {
        let mut t = Texts { names: Vec::new(), chunks: Vec::new(), llama: Vec::new() };
        for (name, file) in TEXTS {
            let ours = chunks(&engine.tokenizer.encode(&std::fs::read_to_string(quality_dir().join(file))?, false), N_CTX);
            let llama = match llama_dir {
                Some(d) if d.join(format!("q4km-{name}.kld")).exists() => Some(LlamaLogits::read(&d.join(format!("q4km-{name}.kld")))?),
                _ => None,
            };
            let ch = match &llama {
                Some(l) => {
                    if l.n_ctx != N_CTX || l.n_vocab > engine.model.cfg.vocab_size {
                        return Err(Error::invalid(format!("q4km-{name}.kld: n_ctx {} / vocab {} don't fit", l.n_ctx, l.n_vocab)));
                    }
                    l.chunks.clone()
                }
                None => ours,
            };
            if ch.is_empty() {
                return Err(Error::invalid(format!("{file}: shorter than one chunk of {N_CTX} tokens")));
            }
            t.names.push(name.into());
            t.chunks.push(ch);
            t.llama.push(llama);
        }
        Ok(t)
    }
}

fn fact_answers(engine: &Engine) -> Result<Vec<(String, bool, String)>> {
    let reference = crate::reference::Reference::load(&crate::reference::reference_dir())?;
    let mut out = Vec::new();
    for (id, needles) in FACTS {
        let Some(p) = reference.prompts.iter().find(|p| p.id == id) else { continue };
        let req = GenRequest {
            messages: p.messages.clone(),
            tools: p.tools.clone(),
            chat: crate::chat::ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() },
            sampling: Some(SamplingParams::greedy()),
            max_tokens: (2 * p.output_ids.len()).max(64),
            stop: vec![],
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let res = engine.generate(&req, &cancel, &mut |_| {})?;
        let text = engine.tokenizer.decode_skip_special(&res.output_ids);
        let ok = needles.iter().all(|n| text.contains(n));
        out.push((id.to_string(), ok, text));
    }
    Ok(out)
}

/// The whole check on one backend: the exact model first (its rows are kept
/// in memory, about 2.5 GB), then each format in `modes`. With `llama_dir`,
/// llama.cpp's Q4_K_M is scored too (as the "llama-q4_k_m" mode).
/// `checkpoints`: other checkpoints of the same model (name, folder), e.g.
/// community quantizations, each loaded as stored and scored against the
/// exact model's logits like a weight format (report mode `ckpt:<name>`).
pub fn run(backend: Arc<dyn crate::backend::Backend>, model_dir: &Path, modes: &[WeightFormat], checkpoints: &[(String, PathBuf)], llama_dir: Option<&Path>, log: &mut dyn Write) -> Result<Vec<ModeReport>> {
    let mut reports = Vec::new();
    let load = |w: WeightFormat| Engine::load(model_dir, backend.clone(), &LoadOptions { load_mtp: false, weights: w, ..Default::default() });
    let _ = writeln!(log, "exact model ...");
    let engine = load(WeightFormat::Bf16)?;
    let vocab = engine.model.cfg.vocab_size;
    let texts = Texts::load(&engine, llama_dir)?;
    let mut exact: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut rep = ModeReport { mode: "bf16".into(), load_seconds: engine.model.load_seconds, ..Default::default() };
    for (ti, ch) in texts.chunks.iter().enumerate() {
        let mut rows = Vec::new();
        for c in ch {
            rows.extend(chunk_log_probs(&engine.model, c)?);
        }
        let mut get = |c: usize, i: usize| rows[c * (N_CTX - 1 - N_CTX / 2) + i].clone();
        rep.texts.push(score_rows(&texts.names[ti], ch, &rows, &mut get));
        exact.push(rows);
    }
    rep.facts = fact_answers(&engine)?;
    let _ = writeln!(log, "{}", line(&rep));
    reports.push(rep);
    drop(engine);
    // llama.cpp's Q4_K_M, from its own logits
    if texts.llama.iter().any(|l| l.is_some()) {
        let mut rep = ModeReport { mode: "llama-q4_k_m".into(), ..Default::default() };
        for (ti, l) in texts.llama.iter().enumerate() {
            if let Some(l) = l {
                let vocab = exact[ti].first().map_or(0, |r| r.len());
                let mut get = |c: usize, i: usize| {
                    let mut v = l.log_probs(c, i);
                    // our vocabulary may be padded past llama.cpp's: those
                    // ids get the row's lowest value
                    let low = v.iter().copied().fold(f32::INFINITY, f32::min);
                    v.resize(vocab, low);
                    v
                };
                rep.texts.push(score_rows(&texts.names[ti], &texts.chunks[ti], &exact[ti], &mut get));
            }
        }
        let _ = writeln!(log, "{}", line(&rep));
        reports.push(rep);
    }
    let lossy = modes.iter().filter(|&&w| w != WeightFormat::Bf16).map(|&w| (w.name().to_string(), None));
    let others = checkpoints.iter().map(|(n, d)| (format!("ckpt:{n}"), Some(d.as_path())));
    for (mode, dir) in lossy.chain(others) {
        let _ = writeln!(log, "{mode} ...");
        let engine = match dir {
            None => load(WeightFormat::parse(&mode).expect("a weight format's own name"))?,
            Some(d) => Engine::load(d, backend.clone(), &LoadOptions { load_mtp: false, ..Default::default() })?,
        };
        if engine.model.cfg.vocab_size != vocab {
            return Err(Error::invalid(format!("{mode}: vocabulary size differs from the exact model's")));
        }
        let mut rep = ModeReport { mode, load_seconds: engine.model.load_seconds, ..Default::default() };
        for (ti, ch) in texts.chunks.iter().enumerate() {
            let mut rows = Vec::new();
            for c in ch {
                rows.push(chunk_log_probs(&engine.model, c)?);
            }
            let mut get = |c: usize, i: usize| rows[c][i].clone();
            rep.texts.push(score_rows(&texts.names[ti], ch, &exact[ti], &mut get));
        }
        rep.facts = fact_answers(&engine)?;
        let _ = writeln!(log, "{}", line(&rep));
        reports.push(rep);
    }
    Ok(reports)
}

/// One line per model for logs.
pub fn line(r: &ModeReport) -> String {
    let mut s = format!("{:<13}", r.mode);
    for t in &r.texts {
        s += &format!(" | {} ppl {:.4} kl {:.5} top1 {:.2}%", t.text, t.ppl, t.kl, 100.0 * t.top1);
    }
    if !r.facts.is_empty() {
        s += &format!(" | facts {}/{}", r.facts_ok(), r.facts.len());
    }
    s
}

/// A format's result against its recorded baseline (`baselines.json`, by
/// backend and mode). Worse means: higher perplexity or KL, lower top-1, or
/// fewer facts, beyond the noise of a legitimate change in summation order
/// (perplexity +0.5%, KL +5% + 1e-4, top-1 -0.5 points).
pub fn compare(r: &ModeReport, base: &Value) -> Vec<String> {
    let mut worse = Vec::new();
    for t in &r.texts {
        let Some(b) = base.get("texts").and_then(|v| v.get(&t.text)) else { continue };
        let g = |k: &str| b.get(k).and_then(|v| v.as_f64());
        // scored on other tokens: not comparable
        let same_tokens = b.get("scored").and_then(|v| v.as_i64()) == Some(t.scored as i64)
            && b.get("tokens").and_then(|v| v.as_str()).is_none_or(|h| h == t.tokens);
        if !same_tokens {
            worse.push(format!("{} {}: scored on other tokens than the baseline (set SQUATCHSERVE_QUALITY_LLAMA as when it was recorded)", r.mode, t.text));
            continue;
        }
        if !(t.ppl.is_finite() && t.kl.is_finite() && t.top1.is_finite()) {
            worse.push(format!("{} {}: a score is not a number (ppl {}, KL {}, top-1 {})", r.mode, t.text, t.ppl, t.kl, t.top1));
            continue;
        }
        if let Some(p) = g("ppl")
            && t.ppl > p * 1.005
        {
            worse.push(format!("{} {}: perplexity {:.4} > baseline {:.4}", r.mode, t.text, t.ppl, p));
        }
        if let Some(k) = g("kl")
            && t.kl > k * 1.05 + 1e-4
        {
            worse.push(format!("{} {}: KL {:.5} > baseline {:.5}", r.mode, t.text, t.kl, k));
        }
        if let Some(a) = g("top1")
            && t.top1 < a - 0.005
        {
            worse.push(format!("{} {}: top-1 {:.2}% < baseline {:.2}%", r.mode, t.text, 100.0 * t.top1, 100.0 * a));
        }
    }
    if let Some(f) = base.get("facts").and_then(|v| v.as_i64())
        && (r.facts_ok() as i64) < f
    {
        worse.push(format!("{}: {} facts right < baseline {f}", r.mode, r.facts_ok()));
    }
    worse
}

/// The recorded baselines (`rust/tests/quality/baselines.json`).
pub fn baselines() -> Result<Value> {
    let text = std::fs::read_to_string(quality_dir().join("baselines.json"))?;
    crate::json::parse(&text).map_err(|e| Error::invalid(format!("baselines.json: {e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_logits_round_trip() {
        // a tiny file in llama-perplexity's format: n_ctx 4, vocab 3, 1 chunk
        let (n_ctx, n_vocab) = (4usize, 3usize);
        let mut b = b"_logits_".to_vec();
        for v in [n_ctx as i32, n_vocab as i32, 1] {
            b.extend(v.to_le_bytes());
        }
        for t in [0i32, 2, 1, 0] {
            b.extend(t.to_le_bytes());
        }
        let nv = 2 * n_vocab.div_ceil(2) + 4;
        // one scored row (n_ctx - 1 - n_ctx/2 = 1): scale 0.5, min -3
        let mut row = vec![0u16; nv];
        let (s, m) = (0.5f32.to_bits(), (-3.0f32).to_bits());
        row[0] = s as u16;
        row[1] = (s >> 16) as u16;
        row[2] = m as u16;
        row[3] = (m >> 16) as u16;
        row[4..7].copy_from_slice(&[0, 6, 2]);
        b.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        let p = std::env::temp_dir().join(format!("squatchserve-quality-{}.kld", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        let l = LlamaLogits::read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(l.chunks, vec![vec![0, 2, 1, 0]]);
        assert_eq!(l.log_probs(0, 0), vec![-3.0, 0.0, -2.0]);
        // a truncated file is refused
        let p2 = std::env::temp_dir().join(format!("squatchserve-quality-{}-b.kld", std::process::id()));
        std::fs::write(&p2, &b[..b.len() - 2]).unwrap();
        assert!(LlamaLogits::read(&p2).is_err());
        std::fs::remove_file(&p2).ok();
    }

    #[test]
    fn baselines_parse() {
        let b = baselines().unwrap();
        for be in ["rocm", "vulkan"] {
            for mode in ["bf16", "fp8", "q8", "q4", "llama-q4_k_m"] {
                let t = b.get(be).and_then(|v| v.get(mode)).and_then(|v| v.get("texts")).unwrap_or_else(|| panic!("{be} {mode}"));
                for text in ["prose", "code"] {
                    assert!(t.get(text).and_then(|v| v.get("kl")).and_then(|v| v.as_f64()).is_some(), "{be} {mode} {text}");
                }
            }
        }
    }

    #[test]
    fn scores_of_identical_rows() {
        let lp = log_softmax(&[1.0, 2.0, 0.5, -1.0]);
        let ch = vec![vec![0u32, 1, 2, 1]];
        let exact = vec![lp.clone()];
        let s = score_rows("t", &ch, &exact, &mut |_, _| lp.clone());
        assert_eq!(s.scored, 1);
        assert!(s.kl.abs() < 1e-9);
        assert_eq!(s.top1, 1.0);
        assert!((s.ppl - (-lp[1] as f64).exp()).abs() < 1e-5);
    }
}

/// What the backends' `quality_*` tests run: `run` with the settings from the
/// environment, then each format against its baseline for this backend.
///   SQUATCHSERVE_MODEL_DIR       the Qwen4-35B-A3B-FP8 folder (required)
///   SQUATCHSERVE_QUALITY_MODES   formats, default "fp8,q8,q4"
///   SQUATCHSERVE_QUALITY_LLAMA   folder with q4km-prose.kld / q4km-code.kld
///                                (llama-perplexity --kl-divergence-base, -c 1024)
///   SQUATCHSERVE_QUALITY_OUT     write the results here as JSON (for new baselines)
/// Returns the reports and every "worse than baseline" finding.
pub fn run_from_env(backend: Arc<dyn crate::backend::Backend>, log: &mut dyn Write) -> Result<(Vec<ModeReport>, Vec<String>)> {
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").ok_or_else(|| Error::invalid("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder"))?;
    // default: every lossy format the backend runs (CUDA has no q8/q4 yet)
    let default_modes = if backend.name() == "cuda" { "fp8" } else { "fp8,q8,q4" };
    let modes: Vec<WeightFormat> = std::env::var("SQUATCHSERVE_QUALITY_MODES")
        .unwrap_or_else(|_| default_modes.into())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| WeightFormat::parse(s.trim()).ok_or_else(|| Error::invalid(format!("unknown weight format {s:?}"))))
        .collect::<Result<_>>()?;
    let llama = std::env::var_os("SQUATCHSERVE_QUALITY_LLAMA").map(PathBuf::from);
    // SQUATCHSERVE_QUALITY_CHECKPOINTS=name=folder[,name=folder...]
    let checkpoints: Vec<(String, PathBuf)> = std::env::var("SQUATCHSERVE_QUALITY_CHECKPOINTS")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| match s.split_once('=') {
            Some((n, d)) if !n.trim().is_empty() && !d.trim().is_empty() => Ok((n.trim().to_string(), PathBuf::from(d.trim()))),
            _ => Err(Error::invalid(format!("SQUATCHSERVE_QUALITY_CHECKPOINTS: {s:?} is not name=folder"))),
        })
        .collect::<Result<_>>()?;
    let name = backend.name().to_string();
    let reports = run(backend, Path::new(&dir), &modes, &checkpoints, llama.as_deref(), log)?;
    if let Some(out) = std::env::var_os("SQUATCHSERVE_QUALITY_OUT") {
        let mut v = Value::obj(Vec::<(String, Value)>::new());
        for r in &reports {
            v.set(&r.mode, r.to_json());
        }
        std::fs::write(out, crate::json::to_string(&Value::obj([(name.clone(), v)])))?;
    }
    let base = baselines()?;
    let mut worse = Vec::new();
    for r in &reports {
        match base.get(&name).and_then(|b| b.get(&r.mode)) {
            Some(b) => worse.extend(compare(r, b)),
            None => {
                let _ = writeln!(log, "no baseline for {name} {} yet", r.mode);
            }
        }
    }
    Ok((reports, worse))
}
