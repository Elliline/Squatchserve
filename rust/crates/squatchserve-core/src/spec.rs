//! Greedy decoding with the model's own MTP head drafting tokens.
//!
//! Each step the main model checks `[last token, draft 1..k]` in one batch
//! (`Model::forward_verify`) and keeps the drafts up to the first one it
//! disagrees with, plus its own next token; the rest is undone
//! (`Model::rollback`). The kept tokens are exactly the ones plain greedy
//! decoding would produce, provided the backend computes a batch of up to
//! k+1 tokens bit for bit like one token at a time
//! (`Backend::batch_invariant`; the CUDA backend's small-batch kernels are
//! built for that and `tests/reference.rs` checks it).
//!
//! Sampled requests can draft too (`MtpOptions::sampled`): each draft is
//! drawn from the head's distribution (with the request's settings) and
//! checked by speculative sampling (`speculative::check`), so the tokens
//! have exactly the distribution plain sampling gives.

use crate::backend::Tensor;
use crate::error::{Error, Result};
use crate::model::{Model, MtpState, SeqState, VerifyCkpt};
use crate::sampling::{argmax, Dist, Sampler, SamplingParams};
use crate::speculative;
use std::time::Instant;

#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    /// Verify steps run.
    pub steps: usize,
    /// Draft tokens proposed and accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// Seconds in the draft head and in verify steps (rollback included).
    pub draft_s: f64,
    pub verify_s: f64,
    /// Seconds to the first token (prompt read + MTP over the prompt).
    pub first_s: f64,
}

/// How many draft tokens to propose.
#[derive(Debug, Clone)]
pub struct MtpOptions {
    /// 1..=7
    pub max_drafts: usize,
    /// Start at one draft; after a step that kept every draft try one more
    /// (up to `max_drafts`), after one that kept none go back one.
    pub adaptive: bool,
    /// Draw and check the drafts with the request's sampler
    /// (`MtpDecoder::step_sampled`) instead of comparing argmaxes.
    pub sampled: bool,
}

impl MtpOptions {
    /// "0"/"off" = no drafting (`Ok(None)`), "N" = N drafts, "aN" =
    /// adaptive up to N (N from 1 to 7).
    pub fn parse(v: &str) -> std::result::Result<Option<MtpOptions>, String> {
        let v = v.trim();
        if v == "0" || v.eq_ignore_ascii_case("off") {
            return Ok(None);
        }
        let (adaptive, n) = match v.strip_prefix('a') {
            Some(n) => (true, n),
            None => (false, v),
        };
        match n.parse::<usize>() {
            Ok(n) if (1..=MAX_DRAFTS).contains(&n) => Ok(Some(MtpOptions { max_drafts: n, adaptive, sampled: false })),
            _ => Err(format!("MTP drafts must be 0 (off), 1-{MAX_DRAFTS}, or aN (adaptive up to N); not {v:?}")),
        }
    }

    /// SQUATCHSERVE_MTP if set (and valid): Some(setting), else None.
    pub fn from_env() -> Option<Option<MtpOptions>> {
        Self::from_env_var("SQUATCHSERVE_MTP")
    }

    pub fn from_env_var(name: &str) -> Option<Option<MtpOptions>> {
        let v = std::env::var(name).ok().filter(|v| !v.trim().is_empty())?;
        Self::parse(&v).ok()
    }

    /// N drafts, not adaptive (None for 0).
    pub fn fixed(n: usize) -> Option<MtpOptions> {
        (n > 0).then(|| MtpOptions { max_drafts: n.min(MAX_DRAFTS), adaptive: false, sampled: false })
    }
}

/// Most drafts per step any backend may use (a verify step is drafts + 1
/// rows; the CUDA small-batch kernels are row-invariant up to 8 rows).
pub const MAX_DRAFTS: usize = 7;

/// Drafting per backend unless set otherwise: (greedy, sampled) drafts per
/// step, each machine's measured best.
/// - CUDA (Sparky): 1 greedy draft (+36% writing speed, cuda-speed night);
///   sampled drafting off until measured to pay.
/// - ROCm and Vulkan (Halo): 1 draft for both (+20-30%, halo-speed).
/// - Metal (Studio): off for both: checking 2 rows costs about 1.8x one
///   row there, so chat replies lose; 1 pays only for code.
/// - CPU: off (a reference backend, not batch-invariant).
pub fn default_drafts(backend: &str) -> (usize, usize) {
    match backend {
        "cuda" => (1, 0),
        "rocm" | "vulkan" => (1, 1),
        _ => (0, 0),
    }
}

/// Drafting changes nothing only for plain greedy decoding: no temperature,
/// no penalties (they depend on the tokens so far, which a draft batch
/// doesn't see).
pub fn plain_greedy(p: &SamplingParams) -> bool {
    p.temperature == 0.0 && p.repetition_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0
}

/// Can a request that isn't `plain_greedy` draft (checked by speculative
/// sampling)? Only with a bounded candidate set (temperature 0, or top_k
/// 1-1023): each step builds 2k+1 distributions on the host, and a
/// vocabulary-wide one costs a full sort each.
pub fn sampled_drafting_ok(p: &SamplingParams) -> bool {
    p.temperature == 0.0 || (p.top_k > 0 && p.top_k < 1024)
}

/// SQUATCHSERVE_MTP_SAMPLED if set and valid (0-7 drafts for sampled requests).
pub fn sampled_drafts_from_env() -> Option<usize> {
    let v = std::env::var("SQUATCHSERVE_MTP_SAMPLED").ok()?;
    v.trim().parse::<usize>().ok().filter(|&n| n <= MAX_DRAFTS)
}

fn rows(model: &Model, t: &Tensor, from: usize, n: usize) -> Result<Tensor> {
    let be = model.backend.as_ref();
    if from == 0 && n == t.rows() {
        return Ok(t.clone());
    }
    let r = be.empty(t.dtype, &[n, t.cols()])?;
    be.copy_rows(&r, 0, t, from, n)?;
    Ok(r)
}

/// Step-by-step drafted greedy decoding of one sequence: `read` the prompt
/// (in pieces if wanted), `start` with the first token, then each `step`
/// returns the next tokens (one or more).
pub struct MtpDecoder<'a> {
    model: &'a Model,
    st: SeqState,
    ms: MtpState,
    ck: VerifyCkpt,
    opts: MtpOptions,
    k: usize,
    /// The prompt read so far, and the streams of its last piece (its MTP
    /// rows wait for the token after the piece).
    prompt: Vec<u32>,
    pending: Option<(usize, Tensor)>,
    /// Main model position (tokens it has kept), the last kept token (not
    /// yet run through it), the next draft and the draft head's streams.
    m: usize,
    x: u32,
    d1: u32,
    /// Sampled drafting: the head's logits for the next draft (it is drawn
    /// at the step, once the sampler has seen the tokens before it).
    q1: Vec<f32>,
    mh_last: Option<Tensor>,
    pub stats: SpecStats,
}

impl<'a> MtpDecoder<'a> {
    pub fn new(model: &'a Model, capacity: usize, opts: &MtpOptions) -> Result<Self> {
        if model.mtp.is_none() {
            return Err(Error::invalid("this model was loaded without its MTP head"));
        }
        let opts = MtpOptions { max_drafts: opts.max_drafts.clamp(1, MAX_DRAFTS), ..opts.clone() };
        let k = if opts.adaptive { 1 } else { opts.max_drafts };
        Ok(MtpDecoder {
            model,
            st: model.new_state(capacity)?,
            ms: model.new_mtp_state(capacity)?,
            ck: VerifyCkpt::default(),
            opts,
            k,
            prompt: Vec::new(),
            pending: None,
            m: 0,
            x: 0,
            d1: 0,
            q1: Vec::new(),
            mh_last: None,
            stats: SpecStats::default(),
        })
    }

    /// Read a piece of the prompt; returns the logits after its last token.
    pub fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let (logits, hs) = self.model.forward_hidden(&mut self.st, ids, None)?;
        if let Some(&first) = ids.first() {
            self.flush_pending(first, false)?;
        }
        self.pending = Some((self.prompt.len(), hs));
        self.prompt.extend_from_slice(ids);
        Ok(logits)
    }

    /// MTP rows for the last piece read, now that the token after it is
    /// known (`last`: the prompt is complete, the next draft comes from them).
    fn flush_pending(&mut self, next: u32, last: bool) -> Result<()> {
        if let Some((p0, hs)) = self.pending.take() {
            let mut ids: Vec<u32> = self.prompt[p0 + 1..].to_vec();
            ids.push(next);
            // only the last chunk's last row needs the head's prediction
            let mh = if !last {
                self.model.mtp_catch_up(&mut self.ms, &hs, &ids, p0)?
            } else if self.opts.sampled {
                let (lg, mh) = self.model.mtp_step_logits(&mut self.ms, &hs, &ids, p0)?;
                self.q1 = lg;
                mh
            } else {
                let (d1, mh) = self.model.mtp_step_last(&mut self.ms, &hs, &ids, p0)?;
                self.d1 = d1;
                mh
            };
            self.mh_last = Some(rows(self.model, &mh, mh.rows() - 1, 1)?);
        }
        Ok(())
    }

    /// Drafting checked by speculative sampling (see `step_sampled`).
    pub fn sampled(&self) -> bool {
        self.opts.sampled
    }

    /// The first output token (the argmax after the prompt) is `x`.
    pub fn start(&mut self, x: u32) -> Result<()> {
        if self.pending.is_none() {
            return Err(Error::invalid("MtpDecoder::start before reading a prompt"));
        }
        self.flush_pending(x, true)?;
        self.m = self.prompt.len();
        self.x = x;
        Ok(())
    }

    /// Cap how far the caches may grow: the prompt plus the most tokens the
    /// request may write (drafting room is added here).
    pub fn set_limit(&mut self, tokens: usize) {
        let room = tokens.saturating_add(self.opts.max_drafts + 2);
        self.st.set_limit(room);
        self.ms.set_limit(room);
    }

    /// Stop drafting and hand over the main model's state, to continue
    /// with plain decoding: it holds every token returned so far except the
    /// last one (that one is the next input). Valid after `start`, between
    /// steps.
    pub fn into_state(self) -> SeqState {
        self.st
    }

    /// One draft + verify step: the next tokens (at least one). A sampled
    /// decoder needs the request's sampler: use `step_sampled`.
    pub fn step(&mut self) -> Result<Vec<u32>> {
        if self.opts.sampled {
            return Err(Error::invalid("a sampled MTP decoder steps with its sampler (step_sampled)"));
        }
        let (model, k) = (self.model, self.k);
        let mut mh_last = self.mh_last.take().ok_or_else(|| Error::invalid("MtpDecoder::step before start"))?;
        let t = Instant::now();
        let mut d = vec![self.d1];
        for j in 1..k {
            let (dj, h2) = model.mtp_step_last(&mut self.ms, &mh_last, &[d[j - 1]], self.m + j - 1)?;
            d.push(dj);
            mh_last = h2;
        }
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut batch = vec![self.x];
        batch.extend_from_slice(&d);
        let (g, hs) = model.forward_verify(&mut self.st, &batch, &mut self.ck)?;
        let mut a = 0;
        while a < k && d[a] == g[a] {
            a += 1;
        }
        model.rollback(&mut self.st, &self.ck, a + 1)?;
        self.stats.verify_s += t.elapsed().as_secs_f64();
        self.stats.steps += 1;
        self.stats.drafted += k;
        self.stats.accepted += a;
        let mut out: Vec<u32> = d[..a].to_vec();
        out.push(g[a]);
        // the draft head catches up on the kept positions
        let t = Instant::now();
        let hk = rows(model, &hs, 0, a + 1)?;
        let (d1, mh) = model.mtp_step_last(&mut self.ms, &hk, &out, self.m)?;
        self.d1 = d1;
        self.mh_last = Some(rows(model, &mh, a, 1)?);
        self.stats.draft_s += t.elapsed().as_secs_f64();
        self.m += a + 1;
        self.x = g[a];
        self.adapt(k, a);
        Ok(out)
    }

    fn adapt(&mut self, k: usize, a: usize) {
        if self.opts.adaptive {
            if a == k {
                self.k = (k + 1).min(self.opts.max_drafts);
            } else if a == 0 {
                self.k = k.saturating_sub(1).max(1);
            }
        }
    }

    /// `step` for a sampled request. `sampler` has observed every token
    /// returned so far (as `Engine` and `Generator` do: each token is
    /// observed before the next step) and is not told about the new ones
    /// here. Each draft is drawn from the head's distribution under the
    /// request's settings (`Sampler::dist`, the penalties counting the
    /// drafts before it); the main model's distributions then accept or
    /// replace them (`speculative::check`), so every returned token is
    /// distributed exactly as plain sampling would draw it.
    pub fn step_sampled(&mut self, sampler: &mut Sampler) -> Result<Vec<u32>> {
        if !self.opts.sampled {
            return Err(Error::invalid("step_sampled on a greedy MTP decoder"));
        }
        let (model, k) = (self.model, self.k);
        let mut mh_last = self.mh_last.take().ok_or_else(|| Error::invalid("MtpDecoder::step_sampled before start"))?;
        if self.q1.is_empty() {
            return Err(Error::backend("sampled MTP step without the head's logits"));
        }
        let t = Instant::now();
        let draw = |lg: &[f32], before: &[u32], qs: &mut Vec<Dist>, s: &mut Sampler| -> u32 {
            let q = s.dist(lg, before);
            let x = if q.fixed { q.ids[0] } else { q.draw(s.uniform()) };
            qs.push(q);
            x
        };
        // before[j]: the tokens after the observed ones that precede draft j
        let mut before: Vec<u32> = Vec::with_capacity(k);
        let mut qs: Vec<Dist> = Vec::with_capacity(k);
        let q1 = std::mem::take(&mut self.q1);
        let mut d = vec![draw(&q1, &before, &mut qs, sampler)];
        for j in 1..k {
            let (lg, h2) = model.mtp_step_logits(&mut self.ms, &mh_last, &[d[j - 1]], self.m + j - 1)?;
            before.push(d[j - 1]);
            d.push(draw(&lg, &before, &mut qs, sampler));
            mh_last = h2;
        }
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut batch = vec![self.x];
        batch.extend_from_slice(&d);
        let (logits, hs) = model.forward_verify_logits(&mut self.st, &batch, &mut self.ck)?;
        let vocab = model.cfg.vocab_size;
        if logits.len() != (k + 1) * vocab {
            return Err(Error::backend("MTP check: wrong number of logit rows"));
        }
        // a: drafts kept; new: the token after them
        let mut before: Vec<u32> = Vec::with_capacity(k);
        let mut res = None;
        for (j, row) in logits.chunks_exact(vocab).enumerate() {
            let p = sampler.dist(row, &before);
            if j == k {
                // every draft kept: the next token as plain sampling draws it
                let x = if p.fixed { p.ids[0] } else { p.draw(sampler.uniform()) };
                res = Some((k, x));
                break;
            }
            let (u, u2) = (sampler.uniform(), sampler.uniform());
            match speculative::check(&p, &qs[j], d[j], u, u2) {
                speculative::Check::Accept => before.push(d[j]),
                speculative::Check::Replace(y) => {
                    res = Some((j, y));
                    break;
                }
            }
        }
        let (a, new) = res.ok_or_else(|| Error::backend("MTP check: no result"))?;
        model.rollback(&mut self.st, &self.ck, a + 1)?;
        self.stats.verify_s += t.elapsed().as_secs_f64();
        self.stats.steps += 1;
        self.stats.drafted += k;
        self.stats.accepted += a;
        let mut out: Vec<u32> = d[..a].to_vec();
        out.push(new);
        // the draft head catches up on the kept positions
        let t = Instant::now();
        let hk = rows(model, &hs, 0, a + 1)?;
        let (lg, mh) = model.mtp_step_logits(&mut self.ms, &hk, &out, self.m)?;
        self.q1 = lg;
        self.mh_last = Some(rows(model, &mh, a, 1)?);
        self.stats.draft_s += t.elapsed().as_secs_f64();
        self.m += a + 1;
        self.x = new;
        self.adapt(k, a);
        Ok(out)
    }
}

/// Plain greedy decoding: `max_new` tokens after `prompt` (stops early
/// after any of `stop`). Also returns the seconds to the first token.
pub fn greedy(model: &Model, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<(Vec<u32>, f64)> {
    let mut st = model.new_state(prompt.len() + max_new + 1)?;
    let t0 = Instant::now();
    let mut logits = model.forward(&mut st, prompt, None)?;
    let first = t0.elapsed().as_secs_f64();
    let mut out = Vec::with_capacity(max_new);
    while out.len() < max_new {
        let x = argmax(&logits);
        out.push(x);
        if stop.contains(&x) || out.len() == max_new {
            break;
        }
        logits = model.forward(&mut st, &[x], None)?;
    }
    Ok((out, first))
}

/// Greedy decoding with `drafts` (1..=7) MTP draft tokens per step.
/// Returns the same tokens as `greedy`.
pub fn greedy_mtp(model: &Model, prompt: &[u32], max_new: usize, drafts: usize, stop: &[u32]) -> Result<(Vec<u32>, SpecStats)> {
    greedy_mtp_with(model, prompt, max_new, &MtpOptions { max_drafts: drafts, adaptive: false, sampled: false }, stop)
}

/// `greedy_mtp` with options. Returns the same tokens as `greedy`.
pub fn greedy_mtp_with(model: &Model, prompt: &[u32], max_new: usize, opts: &MtpOptions, stop: &[u32]) -> Result<(Vec<u32>, SpecStats)> {
    let mut dec = MtpDecoder::new(model, prompt.len() + max_new + opts.max_drafts + 2, opts)?;
    let t0 = Instant::now();
    let logits = dec.read(prompt)?;
    let x = argmax(&logits);
    let mut out = vec![x];
    if !(stop.contains(&x) || max_new <= 1) {
        dec.start(x)?;
    }
    dec.stats.first_s = t0.elapsed().as_secs_f64();
    if stop.contains(&x) || max_new <= 1 {
        return Ok((out, dec.stats));
    }
    'outer: while out.len() < max_new {
        for tok in dec.step()? {
            out.push(tok);
            if stop.contains(&tok) || out.len() >= max_new {
                break 'outer;
            }
        }
    }
    Ok((out, dec.stats))
}
