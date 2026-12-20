//! Decoding with the model's own MTP head drafting tokens.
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
//!
//! With adaptive drafting (`MtpOptions::adaptive`) the number of drafts is
//! chosen step by step, and may be 0: the decoder then decodes plainly
//! (one main-model pass, no draft head) and probes with a draft now and then.

use crate::backend::Tensor;
use crate::error::{Error, Result};
use crate::model::{Model, MtpState, SeqState, VerifyCkpt};
use crate::sampling::{argmax, Dist, Sampler, SamplingParams};
use crate::speculative;
use std::time::Instant;

#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    /// Verify (drafting) steps run.
    pub steps: usize,
    /// Adaptive drafting: plain steps (0 drafts) run, and draft head
    /// catch-ups after a plain stretch.
    pub plain_steps: usize,
    pub resumes: usize,
    /// Draft tokens proposed and accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// Seconds in the draft head and in verify steps (rollback included;
    /// plain steps count as verify time).
    pub draft_s: f64,
    pub verify_s: f64,
    /// Seconds to the first token (prompt read + MTP over the prompt).
    pub first_s: f64,
    /// Per draft position j (0 = first draft): steps that checked draft j
    /// (every draft before it was kept), and steps that kept it.
    pub checked_at: [usize; MAX_DRAFTS],
    pub kept_at: [usize; MAX_DRAFTS],
}

impl SpecStats {
    /// Count one verify step that offered `k` drafts and kept `a`.
    pub(crate) fn record(&mut self, k: usize, a: usize) {
        self.steps += 1;
        self.drafted += k;
        self.accepted += a;
        for c in &mut self.checked_at[..checked(k, a)] {
            *c += 1;
        }
        for c in &mut self.kept_at[..a.min(MAX_DRAFTS)] {
            *c += 1;
        }
    }
}

/// Draft positions a step with `k` drafts that kept `a` checked: every
/// draft up to and including the first rejected one.
fn checked(k: usize, a: usize) -> usize {
    k.min(a + 1).min(MAX_DRAFTS)
}

/// How many draft tokens to propose.
#[derive(Debug, Clone)]
pub struct MtpOptions {
    /// 1..=7
    pub max_drafts: usize,
    /// Choose the number of drafts (0 to `max_drafts`) step by step from
    /// how often each draft position has been kept so far and what a step
    /// of each size costs on this backend (`step_costs`); at 0 the decoder
    /// decodes plainly and tries a one-draft step now and then
    /// (`MtpDecoder::adapt`). Decisions use only past tokens, so greedy
    /// output and the sampled distribution are unchanged.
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

/// A drafter driving one sequence: the MTP head (`MtpDecoder`) or the
/// DFlash2 block drafter (`dflash::DFlashDecoder`). `read` the prompt (in
/// pieces if wanted), `start` with the first token, then each `step`
/// (greedy) or `step_sampled` returns the next tokens (one or more).
pub trait Drafting {
    /// Read a piece of the prompt; the logits after its last token.
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>>;
    /// The first output token (taken from the prompt's logits) is `x`.
    fn start(&mut self, x: u32) -> Result<()>;
    fn step(&mut self) -> Result<Vec<u32>>;
    fn step_sampled(&mut self, sampler: &mut Sampler) -> Result<Vec<u32>>;
    /// Drafting checked by speculative sampling (`step_sampled`).
    fn sampled(&self) -> bool;
    fn stats(&self) -> &SpecStats;
    /// Cap how far the caches may grow (prompt + the most tokens to write).
    fn set_limit(&mut self, tokens: usize);
    /// Stop drafting and hand over the main model's state (it holds every
    /// token returned so far except the last one). Between steps only.
    fn into_state(self: Box<Self>) -> SeqState;
}

impl Drafting for MtpDecoder<'_> {
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        MtpDecoder::read(self, ids)
    }
    fn start(&mut self, x: u32) -> Result<()> {
        MtpDecoder::start(self, x)
    }
    fn step(&mut self) -> Result<Vec<u32>> {
        MtpDecoder::step(self)
    }
    fn step_sampled(&mut self, sampler: &mut Sampler) -> Result<Vec<u32>> {
        MtpDecoder::step_sampled(self, sampler)
    }
    fn sampled(&self) -> bool {
        MtpDecoder::sampled(self)
    }
    fn stats(&self) -> &SpecStats {
        &self.stats
    }
    fn set_limit(&mut self, tokens: usize) {
        MtpDecoder::set_limit(self, tokens)
    }
    fn into_state(self: Box<Self>) -> SeqState {
        MtpDecoder::into_state(*self)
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
/// - Metal (Studio): adaptive up to 3 for both (`default_adaptive`): a
///   fixed draft loses on chat there (checking 2 rows costs ~1.56x one row),
///   adaptive drafting falls back to plain decoding on chat (within 2%)
///   and drafts on code (+19-23%; studio-speed-4).
/// - CPU: off (a reference backend, not batch-invariant).
pub fn default_drafts(backend: &str) -> (usize, usize) {
    match backend {
        "cuda" => (1, 0),
        "rocm" | "vulkan" => (1, 1),
        "metal" => (3, 3),
        _ => (0, 0),
    }
}

/// Adaptive drafting per backend unless SQUATCHSERVE_MTP says otherwise.
/// - Metal: on (up to 3 drafts): drafting pays for code, and with
///   adaptive drafting chat falls back to plain decoding.
pub fn default_adaptive(backend: &str) -> bool {
    backend == "metal"
}

/// Wall time of a step with k drafts (index k) relative to a plain decoding
/// step, per backend and for greedy or sampled requests: what adaptive
/// drafting weighs the expected tokens against. Metal: measured on the
/// Studio (M5 Max, Qwen4-35B-A3B 4-bit; bench mtpprof and gen); others: a
/// rough guess until measured.
pub fn step_costs(backend: &str, sampled: bool) -> [f32; MAX_DRAFTS + 1] {
    match (backend, sampled) {
        // 1-3 drafts: bench mtpprof against plain (1.52, 1.90, 2.20), a
        // little more on short chat replies (1.56 greedy, 1.57 sampled in
        // bench gen); sampled steps also copy every row's logits to the host
        ("metal", false) => [1.0, 1.54, 1.93, 2.23, 2.55, 2.85, 3.15, 3.45],
        ("metal", true) => [1.0, 1.56, 1.96, 2.27, 2.6, 2.9, 3.2, 3.5],
        _ => [1.0, 1.35, 1.65, 1.95, 2.25, 2.55, 2.85, 3.15],
    }
}

/// Adaptive drafting: plain steps between one-draft probes start at this
/// many and double (to `PROBE_GAP_MAX`) while probes keep choosing plain.
const PROBE_GAP_MIN: usize = 16;
const PROBE_GAP_MAX: usize = 64;
/// How fast the kept-draft estimates follow new steps: an average over
/// the steps seen (the starting guess counting as one) until it has this
/// weight, then an exponential average.
const KEEP_RATE: f32 = 0.2;
/// Adaptive drafting: the draft head catches up only on the last this many
/// rows of the prompt and of each plain stretch. Its own attention over
/// older positions adds little (Studio, Qwen4-35B-A3B: first drafts kept
/// 92-94% on code either way; 44 of 51 vs 45 of 50 at 3,500 tokens), and a
/// full catch-up costs ~0.15 ms a row, more than a plain stretch saves.
const CATCH_UP_TAIL: usize = 4;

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

/// SQUATCHSERVE_MTP_SAMPLED if set and valid: drafts per step for sampled
/// requests, read like SQUATCHSERVE_MTP ("0"/"off", "N", "aN"):
/// (drafts, adaptive).
pub fn sampled_drafts_from_env() -> Option<(usize, bool)> {
    MtpOptions::from_env_var("SQUATCHSERVE_MTP_SAMPLED").map(|o| o.map_or((0, false), |o| (o.max_drafts, o.adaptive)))
}

pub(crate) fn rows(model: &Model, t: &Tensor, from: usize, n: usize) -> Result<Tensor> {
    let be = model.backend.as_ref();
    if from == 0 && n == t.rows() {
        return Ok(t.clone());
    }
    let r = be.empty(t.dtype, &[n, t.cols()])?;
    be.copy_rows(&r, 0, t, from, n)?;
    Ok(r)
}

/// Step-by-step drafted decoding of one sequence: `read` the prompt (in
/// pieces if wanted), `start` with the first token, then each `step` (greedy)
/// or `step_sampled` returns the next tokens (one or more).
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
    /// Confidence-gated drafting (SQUATCHSERVE_MTP_CONF=τ, greedy only): a
    /// draft after the first is made only when the head gave the one
    /// before it probability ≥ τ (0: off, always `k` drafts). `p1`: the
    /// head's probability of `d1`.
    conf: f32,
    p1: f32,
    pub stats: SpecStats,
    /// Adaptive drafting: estimated chance that draft j is kept when the
    /// ones before it were, and each step size's relative cost.
    keep: [f32; MAX_DRAFTS],
    seen: [usize; MAX_DRAFTS],
    costs: [f32; MAX_DRAFTS + 1],
    /// Plain stretch (k = 0): the main model's streams for the tokens
    /// decoded plainly (rows from position `plain_p0`) and the token after
    /// each; the draft head catches up on them before the next draft.
    plain_hs: Option<Tensor>,
    plain_ids: Vec<u32>,
    plain_p0: usize,
    /// Plain steps left before the next one-draft probe, and the next gap.
    plain_left: usize,
    probe_gap: usize,
}

/// SQUATCHSERVE_MTP_CONF=τ (0 < τ < 1): confidence-gated greedy drafting
/// (see `MtpDecoder::conf`); unset or anything else: off. Read once.
pub(crate) fn conf_threshold() -> f32 {
    static C: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("SQUATCHSERVE_MTP_CONF").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|&t| t > 0.0 && t < 1.0).unwrap_or(0.0))
}

/// Most plain steps between draft head catch-ups (the stretch buffer's rows).
const PLAIN_CAP: usize = PROBE_GAP_MAX;

impl<'a> MtpDecoder<'a> {
    pub fn new(model: &'a Model, capacity: usize, opts: &MtpOptions) -> Result<Self> {
        if model.mtp.is_none() {
            return Err(Error::invalid("this model was loaded without its MTP head"));
        }
        let opts = MtpOptions { max_drafts: opts.max_drafts.clamp(1, MAX_DRAFTS), ..opts.clone() };
        let costs = step_costs(model.backend.name(), opts.sampled);
        // before any step: a first draft kept about 3 times in 4, later ones about half the time
        let mut keep = [0.5f32; MAX_DRAFTS];
        keep[0] = 0.75;
        let k = if opts.adaptive { best_drafts(&keep, &costs, opts.max_drafts).max(1) } else { opts.max_drafts };
        let conf = if opts.sampled { 0.0 } else { conf_threshold() };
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
            conf,
            p1: 1.0,
            stats: SpecStats::default(),
            keep,
            seen: [0; MAX_DRAFTS],
            costs,
            plain_hs: None,
            plain_ids: Vec::new(),
            plain_p0: 0,
            plain_left: 0,
            probe_gap: PROBE_GAP_MIN,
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
    /// Adaptive drafting skips earlier pieces and runs only the last piece's
    /// last `CATCH_UP_TAIL` rows (fewer if that piece is shorter).
    fn flush_pending(&mut self, next: u32, last: bool) -> Result<()> {
        if let Some((p0, hs)) = self.pending.take() {
            let mut ids: Vec<u32> = self.prompt[p0 + 1..].to_vec();
            ids.push(next);
            let tail = if self.opts.adaptive { CATCH_UP_TAIL } else { 0 };
            if !last && tail > 0 {
                return Ok(());
            }
            let (p0, hs, ids) = if tail > 0 && ids.len() > tail {
                let n = ids.len();
                (p0 + n - tail, rows(self.model, &hs, n - tail, tail)?, ids[n - tail..].to_vec())
            } else {
                (p0, hs, ids)
            };
            // only the last chunk's last row needs the head's prediction
            let mh = if !last {
                self.model.mtp_catch_up(&mut self.ms, &hs, &ids, p0)?
            } else if self.opts.sampled {
                let (lg, mh) = self.model.mtp_step_logits(&mut self.ms, &hs, &ids, p0)?;
                self.q1 = lg;
                mh
            } else if self.conf > 0.0 {
                let (d1, p1, mh) = self.model.mtp_step_last_conf(&mut self.ms, &hs, &ids, p0)?;
                (self.d1, self.p1) = (d1, p1);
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

    /// One draft + verify step, or a plain step when adaptive drafting chose
    /// 0 drafts: the next tokens (at least one). A sampled
    /// decoder needs the request's sampler: use `step_sampled`.
    pub fn step(&mut self) -> Result<Vec<u32>> {
        if self.opts.sampled {
            return Err(Error::invalid("a sampled MTP decoder steps with its sampler (step_sampled)"));
        }
        if self.k == 0 {
            return self.step_plain(None);
        }
        self.resume()?;
        let (model, k) = (self.model, self.k);
        let mut mh_last = self.mh_last.take().ok_or_else(|| Error::invalid("MtpDecoder::step before start"))?;
        let t = Instant::now();
        let mut d = vec![self.d1];
        let mut p = self.p1;
        for j in 1..k {
            // gated: draft j+1 only if the head was sure enough of draft j
            if self.conf > 0.0 && p < self.conf {
                break;
            }
            let (dj, h2) = if self.conf > 0.0 {
                let (dj, pj, h2) = model.mtp_step_last_conf(&mut self.ms, &mh_last, &[d[j - 1]], self.m + j - 1)?;
                p = pj;
                (dj, h2)
            } else {
                model.mtp_step_last(&mut self.ms, &mh_last, &[d[j - 1]], self.m + j - 1)?
            };
            d.push(dj);
            mh_last = h2;
        }
        // the drafts this step offers (fewer than k when the gate stopped it)
        let k = d.len();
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
        self.stats.record(k, a);
        let mut out: Vec<u32> = d[..a].to_vec();
        out.push(g[a]);
        // the draft head catches up on the kept positions
        let t = Instant::now();
        let hk = rows(model, &hs, 0, a + 1)?;
        let (d1, mh) = if self.conf > 0.0 {
            let (d1, p1, mh) = model.mtp_step_last_conf(&mut self.ms, &hk, &out, self.m)?;
            self.p1 = p1;
            (d1, mh)
        } else {
            model.mtp_step_last(&mut self.ms, &hk, &out, self.m)?
        };
        self.d1 = d1;
        self.mh_last = Some(rows(model, &mh, a, 1)?);
        self.stats.draft_s += t.elapsed().as_secs_f64();
        self.m += a + 1;
        self.x = g[a];
        self.adapt(k, a);
        Ok(out)
    }

    /// Adaptive drafting after a step with `k` drafts that kept `a`:
    /// update the kept-draft estimates of the positions checked, then take
    /// the step size with the most expected tokens per unit of cost. At 0,
    /// decode plainly for `probe_gap` tokens, then probe with one draft.
    fn adapt(&mut self, k: usize, a: usize) {
        if !self.opts.adaptive {
            return;
        }
        for j in 0..checked(k, a) {
            let kept = if a > j { 1.0 } else { 0.0 };
            self.seen[j] += 1;
            let rate = (1.0 / (self.seen[j] + 1) as f32).max(KEEP_RATE);
            self.keep[j] += rate * (kept - self.keep[j]);
        }
        let best = best_drafts(&self.keep, &self.costs, self.opts.max_drafts);
        if best == 0 {
            self.k = 0;
            self.plain_left = self.probe_gap;
            self.probe_gap = (self.probe_gap * 2).min(PROBE_GAP_MAX);
        } else {
            self.k = best;
            self.probe_gap = PROBE_GAP_MIN;
        }
    }

    /// A plain step (adaptive drafting at 0 drafts): the main model alone
    /// on the last token, the next token by argmax or by the request's
    /// sampler exactly as plain sampling draws it. The streams wait for the
    /// draft head (`resume`).
    fn step_plain(&mut self, sampler: Option<&mut Sampler>) -> Result<Vec<u32>> {
        let model = self.model;
        let be = model.backend.as_ref();
        let t = Instant::now();
        let (mut logits, hs) = model.forward_hidden(&mut self.st, &[self.x], None)?;
        let next = match sampler {
            None => argmax(&logits),
            Some(s) => s.sample(&mut logits),
        };
        if self.plain_ids.is_empty() {
            self.plain_p0 = self.m;
        }
        let buf = match &self.plain_hs {
            Some(b) => b.clone(),
            None => {
                let b = be.empty(hs.dtype, &[PLAIN_CAP, hs.cols()])?;
                self.plain_hs = Some(b.clone());
                b
            }
        };
        be.copy_rows(&buf, self.plain_ids.len(), &hs, 0, 1)?;
        self.plain_ids.push(next);
        self.stats.plain_steps += 1;
        self.stats.verify_s += t.elapsed().as_secs_f64();
        self.m += 1;
        self.x = next;
        self.plain_left = self.plain_left.saturating_sub(1);
        if self.plain_left == 0 || self.plain_ids.len() == PLAIN_CAP {
            // probe: one draft next step
            self.k = 1;
        }
        Ok(vec![next])
    }

    /// After a plain stretch: the draft head catches up on its tokens in
    /// one pass and predicts the next draft.
    fn resume(&mut self) -> Result<()> {
        if self.plain_ids.is_empty() {
            return Ok(());
        }
        let (model, n) = (self.model, self.plain_ids.len());
        let buf = self.plain_hs.clone().ok_or_else(|| Error::backend("MTP: plain stretch without its streams"))?;
        let t = Instant::now();
        let skip = n.saturating_sub(CATCH_UP_TAIL);
        let hs = rows(model, &buf, skip, n - skip)?;
        let tids = self.plain_ids[skip..].to_vec();
        let p0 = self.plain_p0 + skip;
        let n = n - skip;
        let mh = if self.opts.sampled {
            let (lg, mh) = model.mtp_step_logits(&mut self.ms, &hs, &tids, p0)?;
            self.q1 = lg;
            mh
        } else if self.conf > 0.0 {
            let (d1, p1, mh) = model.mtp_step_last_conf(&mut self.ms, &hs, &tids, p0)?;
            (self.d1, self.p1) = (d1, p1);
            mh
        } else {
            let (d1, mh) = model.mtp_step_last(&mut self.ms, &hs, &tids, p0)?;
            self.d1 = d1;
            mh
        };
        self.mh_last = Some(rows(model, &mh, n - 1, 1)?);
        self.plain_ids.clear();
        self.stats.resumes += 1;
        self.stats.draft_s += t.elapsed().as_secs_f64();
        Ok(())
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
        if self.k == 0 {
            return self.step_plain(Some(sampler));
        }
        self.resume()?;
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
        self.stats.record(k, a);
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

/// The number of drafts (0..=max) with the most expected tokens per unit
/// of step cost: k drafts give 1 + keep[0] + keep[0]·keep[1] + ... tokens.
fn best_drafts(keep: &[f32; MAX_DRAFTS], costs: &[f32; MAX_DRAFTS + 1], max: usize) -> usize {
    let (mut best, mut best_rate) = (0, 1.0 / costs[0]);
    let (mut expect, mut reach) = (1.0f32, 1.0f32);
    for k in 1..=max.min(MAX_DRAFTS) {
        reach *= keep[k - 1];
        expect += reach;
        let rate = expect / costs[k];
        if rate > best_rate {
            (best, best_rate) = (k, rate);
        }
    }
    best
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_drafts_weighs_kept_drafts_against_step_cost() {
        let costs = step_costs("metal", false);
        let mut keep = [0.5f32; MAX_DRAFTS];
        // chat-like: half the first drafts kept, below a step's cost: plain
        keep[0] = 0.5;
        assert_eq!(best_drafts(&keep, &costs, 3), 0);
        // code-like: first drafts nearly always kept, later ones half: one draft
        keep[0] = 0.93;
        assert_eq!(best_drafts(&keep, &costs, 3), 1);
        // every draft nearly always kept: as many as allowed
        keep = [0.99; MAX_DRAFTS];
        assert_eq!(best_drafts(&keep, &costs, 3), 3);
        assert_eq!(best_drafts(&keep, &costs, 1), 1);
    }

    #[test]
    fn checked_positions_stop_at_the_first_rejected_draft() {
        assert_eq!(checked(3, 0), 1);
        assert_eq!(checked(3, 1), 2);
        assert_eq!(checked(3, 3), 3);
        assert_eq!(checked(9, 9), MAX_DRAFTS);
    }
}
