//! Picking the drafter while the answer is written (Halo, 2026-12-20).
//!
//! `PickDecoder` drafts one greedy sequence with either the MTP head or the
//! DFlash2 block drafter, and changes between them as it goes, by measured
//! speed: for each drafter it keeps the tokens it gave and the wall time
//! its steps took (recent steps counting most), keeps the faster one, and
//! now and then tries the other for a few steps to see whether that has
//! become faster (a code block starting inside a chat reply, or the
//! reverse). What it measures already counts what is being written (how
//! many guesses land), the drafters' step costs and the chat's length.
//!
//! Both drafters stay ready to take over at any step:
//! - the DFlash2 context gets every kept token (from the target's taps,
//!   captured on every pass, as `DFlashDecoder` does);
//! - the MTP head reads the prompt's last rows, catches up on every kept token
//!   while it drafts, and, while DFlash2 drafts, only on the last tokens
//!   before it takes over (as adaptive MTP drafting does after a plain
//!   stretch: the head's own attention over older positions adds little).
//!
//! Every token is checked by the main model exactly as either drafter's
//! own decoder checks it, so the output is what plain greedy decoding
//! gives, whichever drafter proposed it.
//!
//! Settings: SQUATCHSERVE_PICK=0 turns it off (the old pick from the last
//! user message); SQUATCHSERVE_PICK_LOG=1 prints one line per request.

use crate::backend::Tensor;
use crate::dflash::{drafts_to_check, DFlash2, DraftState};
use crate::error::{Error, Result};
use crate::model::{Model, MtpState, SeqState, VerifyCkpt};
use crate::sampling::Sampler;
use crate::spec::{conf_threshold, rows, Drafting, SpecStats, MAX_DRAFTS};
use std::time::Instant;

/// Whether drafter picking is on (SQUATCHSERVE_PICK, default on). Read once.
pub fn pick_on() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| !matches!(std::env::var("SQUATCHSERVE_PICK").ok().as_deref().map(str::trim), Some("0" | "off" | "false")))
}

/// SQUATCHSERVE_PICK_LOG: 1 = a line per request, 2 = also one per step.
fn pick_log_level() -> u8 {
    static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("SQUATCHSERVE_PICK_LOG").ok().as_deref().map(str::trim) {
        Some("1" | "on" | "true") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

fn pick_log() -> bool {
    pick_log_level() > 0
}

/// Prompt rows the MTP head reads: SQUATCHSERVE_PICK_MTP_PROMPT = a number,
/// or "all" (0); default `PROMPT_TAIL`. Read once.
fn mtp_prompt_rows() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("SQUATCHSERVE_PICK_MTP_PROMPT").ok().as_deref().map(str::trim) {
        Some("all" | "0") => 0,
        Some(v) => v.parse().ok().filter(|&n: &usize| n > 0).unwrap_or(PROMPT_TAIL),
        None => PROMPT_TAIL,
    })
}

/// Prompt rows the MTP head reads by default.
const PROMPT_TAIL: usize = 64;

/// How fast recent steps are forgotten (per step of that drafter).
const DECAY: f64 = 0.85;
/// Steps with the first drafter before the first try of the other.
const FIRST_TRY: usize = 8;
/// Steps a try lasts: DFlash2's, and MTP's, whose first `MTP_WARM` steps
/// don't count (its head has only caught up on the last few tokens).
const TRY_STEPS: usize = 6;
const MTP_TRY_STEPS: usize = 8;
const MTP_WARM: usize = 2;
/// Steps between tries: from `GAP_MIN`, doubling to `GAP_MAX` while the
/// tries keep losing.
const GAP_MIN: usize = 24;
const GAP_MAX: usize = 192;
/// The other drafter must be this much faster to take over.
const MARGIN: f64 = 0.03;
/// Kept tokens the MTP head catches up on when it takes over.
const TAIL: usize = 8;

/// One drafter's recent speed: tokens and seconds, older steps fading.
#[derive(Default, Clone, Copy)]
struct Speed {
    tok: f64,
    sec: f64,
    steps: f64,
}

impl Speed {
    fn add(&mut self, tokens: usize, secs: f64) {
        self.tok = self.tok * DECAY + tokens as f64;
        self.sec = self.sec * DECAY + secs;
        self.steps = self.steps * DECAY + 1.0;
    }
    fn rate(&self) -> Option<f64> {
        (self.sec > 0.0).then(|| self.tok / self.sec)
    }
    fn per_step(&self) -> Option<(f64, f64)> {
        (self.steps > 0.0).then(|| (self.tok / self.steps, self.sec / self.steps))
    }
    fn scale(&mut self, f: f64) {
        self.tok *= f;
        self.sec *= f;
        self.steps *= f;
    }
}

/// A DFlash2 step's time over an MTP step's, as last measured on this
/// server (a try, any request), for guessing DFlash2's speed from its
/// silent drafts before it has run in a request. Starts at a rough guess.
static STEP_RATIO: std::sync::Mutex<f64> = std::sync::Mutex::new(1.35);
/// Silent DFlash2 drafts while MTP drafts: one every this many steps
/// (SQUATCHSERVE_PICK_SHADOW; default 0, off: on Halo a silent draft costs
/// about 8 ms against an MTP step's 25, so it slowed chat by 15%).
fn shadow_every() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("SQUATCHSERVE_PICK_SHADOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}
/// Without silent drafts: DFlash2 is tried only while MTP's recent steps
/// give at least this many tokens each (its guesses landing well, text
/// DFlash2's longer blocks could use), and MTP is tried only while
/// DFlash2's give fewer than `DFL_GATE`. Halo, 2026-12-20, tokens a step:
/// MTP 1.9-2.5 on chat and explanations, 3.4 writing code; DFlash2 1.7-2.4
/// on chat, 4.6 writing code.
const MTP_GATE: f64 = 3.0;
const DFL_GATE: f64 = 3.5;
/// Silent drafts resolved before they may call for a try.
const SHADOW_MIN: f64 = 3.0;

pub struct PickDecoder<'a> {
    model: &'a Model,
    dr: &'a DFlash2,
    st: SeqState,
    ms: MtpState,
    ds: DraftState,
    ck: VerifyCkpt,
    /// drafts per step: MTP (gated by `conf`) and DFlash2
    k_mtp: usize,
    k_dfl: usize,
    conf: f32,
    /// prompt rows the MTP head reads (0: all; SQUATCHSERVE_PICK_MTP_PROMPT)
    prompt_tail: usize,
    /// prompt read so far, and the streams of its last piece (MTP)
    prompt: Vec<u32>,
    pending: Option<(usize, Tensor)>,
    /// tokens kept by the target, the last kept token (not yet run)
    m: usize,
    x: u32,
    started: bool,
    /// MTP: the next draft, its probability and the head's last stream,
    /// valid while `mtp_ready`
    d1: u32,
    p1: f32,
    mh_last: Option<Tensor>,
    mtp_ready: bool,
    /// while DFlash2 drafts: the last steps' kept rows (position, streams,
    /// the token after each), for the MTP head to catch up on
    tail: Vec<(usize, Tensor, Vec<u32>)>,
    /// the drafter in use (true: DFlash2), its speeds, and the try plan
    dfl: bool,
    speed: [Speed; 2],
    /// steps left in a try of the other drafter (0: not trying)
    trying: usize,
    /// steps of the current drafter until the next try, and the next gap
    until_try: usize,
    gap: usize,
    pub stats: SpecStats,
    log: PickLog,
    /// every token returned so far; a silent DFlash2 draft made while MTP
    /// drafts (index into `written` of its first token, its drafts) and how
    /// many tokens a step such drafts would have given (recent counting
    /// most; real DFlash2 steps count too)
    written: Vec<u32>,
    shadow: Option<(usize, Vec<u32>)>,
    dfl_guess: Speed,
    /// tests: the drafter per step, cycling (true: DFlash2), instead of
    /// the measured pick
    force: Vec<bool>,
    steps: usize,
}

/// Tokens from each drafter and changes of drafter, printed when the
/// request ends (SQUATCHSERVE_PICK_LOG=1).
#[derive(Default)]
struct PickLog {
    prompt: usize,
    tokens: [usize; 2],
    switches: usize,
    last_dfl: bool,
    rates: [Option<f64>; 2],
    /// Each drafter's guesses checked and kept (MTP, DFlash2).
    guesses: [[usize; 2]; 2],
    started: bool,
}

impl Drop for PickLog {
    fn drop(&mut self) {
        if pick_log() && self.started {
            let r = |s: Option<f64>| s.map_or("-".to_string(), |r| format!("{r:.1}"));
            eprintln!(
                "squatchserve: pick: prompt {} tokens {} (MTP {}, DFlash2 {}), switches {}, last drafter {}, recent tok/s MTP {} DFlash2 {}, guesses kept MTP {}/{} DFlash2 {}/{}",
                self.prompt,
                self.tokens[0] + self.tokens[1],
                self.tokens[0],
                self.tokens[1],
                self.switches,
                if self.last_dfl { "DFlash2" } else { "MTP" },
                r(self.rates[0]),
                r(self.rates[1]),
                self.guesses[0][1],
                self.guesses[0][0],
                self.guesses[1][1],
                self.guesses[1][0]
            );
        }
    }
}

impl<'a> PickDecoder<'a> {
    /// `dfl_first`: start with DFlash2 (the old pick's guess from the
    /// request), else MTP.
    pub fn new(model: &'a Model, dr: &'a DFlash2, capacity: usize, k_mtp: usize, k_dfl: usize, dfl_first: bool) -> Result<Self> {
        if model.mtp.is_none() {
            return Err(Error::invalid("this model was loaded without its MTP head"));
        }
        let cap = model.backend.invariant_rows().saturating_sub(1).min(MAX_DRAFTS);
        let k_mtp = k_mtp.clamp(1, cap.max(1));
        let k_dfl = k_dfl.clamp(1, (dr.cfg.block_size - 1).min(cap.max(1)));
        let mut st = model.new_state(capacity)?;
        st.taps = Some(dr.taps());
        Ok(PickDecoder {
            model,
            dr,
            st,
            ms: model.new_mtp_state(capacity)?,
            ds: DraftState::new(dr, model.backend.as_ref(), capacity)?,
            ck: VerifyCkpt::default(),
            k_mtp,
            k_dfl,
            conf: conf_threshold(),
            prompt_tail: mtp_prompt_rows(),
            prompt: Vec::new(),
            pending: None,
            m: 0,
            x: 0,
            started: false,
            d1: 0,
            p1: 1.0,
            mh_last: None,
            mtp_ready: false,
            tail: Vec::new(),
            dfl: dfl_first,
            speed: [Speed::default(); 2],
            trying: 0,
            until_try: FIRST_TRY,
            gap: GAP_MIN,
            stats: SpecStats::default(),
            log: PickLog::default(),
            written: Vec::new(),
            shadow: None,
            dfl_guess: Speed::default(),
            force: Vec::new(),
            steps: 0,
        })
    }

    /// The MTP head on kept rows `hs` (positions from `p0`, `ids` the token
    /// after each): its next draft when `last`, else only its caches.
    fn mtp_on(&mut self, hs: &Tensor, ids: &[u32], p0: usize, last: bool) -> Result<()> {
        let model = self.model;
        if !last {
            model.mtp_catch_up(&mut self.ms, hs, ids, p0)?;
            return Ok(());
        }
        let mh = if self.conf > 0.0 {
            let (d1, p1, mh) = model.mtp_step_last_conf(&mut self.ms, hs, ids, p0)?;
            (self.d1, self.p1) = (d1, p1);
            mh
        } else {
            let (d1, mh) = model.mtp_step_last(&mut self.ms, hs, ids, p0)?;
            (self.d1, self.p1) = (d1, 1.0);
            mh
        };
        self.mh_last = Some(rows(model, &mh, mh.rows() - 1, 1)?);
        self.mtp_ready = true;
        Ok(())
    }

    /// MTP rows for the last prompt piece, now that the token after it is
    /// known. With `prompt_tail` (the default), the head reads only the
    /// prompt's last `prompt_tail` rows, at `start`: a full read costs about
    /// 0.17 ms a token on Halo (2.8 s at 16K tokens), more than its better
    /// first drafts give back.
    fn flush_pending(&mut self, next: u32, last: bool) -> Result<()> {
        if self.prompt_tail > 0 && !last {
            self.pending = None;
            return Ok(());
        }
        if let Some((p0, hs)) = self.pending.take() {
            let mut ids: Vec<u32> = self.prompt[p0 + 1..].to_vec();
            ids.push(next);
            let n = ids.len();
            let skip = if self.prompt_tail > 0 { n.saturating_sub(self.prompt_tail) } else { 0 };
            if skip > 0 {
                let hs = rows(self.model, &hs, skip, n - skip)?;
                self.mtp_on(&hs, &ids[skip..], p0 + skip, last)?;
            } else {
                self.mtp_on(&hs, &ids, p0, last)?;
            }
        }
        Ok(())
    }

    /// The MTP head takes over: catch up on the tail kept while DFlash2
    /// drafted.
    fn mtp_take_over(&mut self) -> Result<()> {
        let tail = std::mem::take(&mut self.tail);
        if tail.is_empty() {
            return Err(Error::backend("pick: MTP has nothing to catch up on"));
        }
        let n = tail.len();
        for (i, (p0, hs, ids)) in tail.into_iter().enumerate() {
            self.mtp_on(&hs, &ids, p0, i + 1 == n)?;
        }
        self.stats.resumes += 1;
        Ok(())
    }

    /// The DFlash2 context gets the first `rows` rows of the last pass.
    fn dfl_keep(&mut self, rows: usize) -> Result<()> {
        let taps = self.model.take_taps(&mut self.st)?;
        self.dr.add_context(self.model.backend.as_ref(), &mut self.ds, &taps, rows)
    }

    fn step_mtp(&mut self) -> Result<Vec<u32>> {
        if !self.mtp_ready {
            self.mtp_take_over()?;
        }
        if shadow_every() > 0 && self.shadow.is_none() && self.steps % shadow_every() == 0 {
            // what DFlash2 would draft here (its context is up to date);
            // checked against the tokens as they come
            let t = Instant::now();
            let scores = self.dr.draft_block(self.model, &mut self.ds, self.x, self.k_dfl + 1)?;
            let (mut d, conf) = self.dr.greedy_path(&scores, self.x);
            let k = if self.dr.cutoff > 0.0 { drafts_to_check(&conf, self.dr.cutoff) } else { self.k_dfl };
            d.truncate(k);
            self.shadow = Some((self.written.len(), d));
            self.stats.draft_s += t.elapsed().as_secs_f64();
        }
        let model = self.model;
        let t = Instant::now();
        let mut mh_last = self.mh_last.take().ok_or_else(|| Error::backend("pick: MTP step without the head's stream"))?;
        let mut d = vec![self.d1];
        let mut p = self.p1;
        for j in 1..self.k_mtp {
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
        let k = d.len();
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        // where this step's tokens start: the head's catch-up on the kept
        // rows goes there (verify moves self.m past them), as in spec.rs
        let m = self.m;
        let (out, hk) = self.verify(&d, k)?;
        self.stats.verify_s += t.elapsed().as_secs_f64();
        self.log.guesses[0][0] += k;
        self.log.guesses[0][1] += out.len() - 1;
        let t = Instant::now();
        self.mtp_on(&hk, &out, m, true)?;
        self.stats.draft_s += t.elapsed().as_secs_f64();
        Ok(out)
    }

    fn step_dfl(&mut self) -> Result<Vec<u32>> {
        let t = Instant::now();
        let scores = self.dr.draft_block(self.model, &mut self.ds, self.x, self.k_dfl + 1)?;
        let (mut d, conf) = self.dr.greedy_path(&scores, self.x);
        let k = if self.dr.cutoff > 0.0 { drafts_to_check(&conf, self.dr.cutoff) } else { self.k_dfl };
        d.truncate(k);
        self.stats.draft_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let m = self.m;
        let (out, hk) = self.verify(&d, k)?;
        self.stats.verify_s += t.elapsed().as_secs_f64();
        self.log.guesses[1][0] += k;
        self.log.guesses[1][1] += out.len() - 1;
        // the MTP head no longer follows: keep the last rows for it
        self.mtp_ready = false;
        self.mh_last = None;
        self.tail.push((m, hk, out.clone()));
        while self.tail.len() > 1 && self.tail[1..].iter().map(|t| t.2.len()).sum::<usize>() >= TAIL {
            self.tail.remove(0);
        }
        Ok(out)
    }

    /// Check drafts `d` (the first `k`), roll back to the kept ones, give
    /// the DFlash2 context their rows: the new tokens and the kept rows'
    /// streams.
    fn verify(&mut self, d: &[u32], k: usize) -> Result<(Vec<u32>, Tensor)> {
        let model = self.model;
        let mut batch = vec![self.x];
        batch.extend_from_slice(&d[..k]);
        let (g, hs) = model.forward_verify(&mut self.st, &batch, &mut self.ck)?;
        let mut a = 0;
        while a < k && d[a] == g[a] {
            a += 1;
        }
        model.rollback(&mut self.st, &self.ck, a + 1)?;
        self.dfl_keep(a + 1)?;
        self.stats.record(k, a);
        let mut out = d[..a].to_vec();
        out.push(g[a]);
        let hk = rows(model, &hs, 0, a + 1)?;
        self.m += a + 1;
        self.x = g[a];
        Ok((out, hk))
    }

    /// Tests: use the drafters in this order, cycling (true: DFlash2).
    pub fn force(&mut self, pattern: &[bool]) {
        self.force = pattern.to_vec();
    }

    /// Which drafter the next step uses, from the try plan.
    fn next_dfl(&mut self) -> bool {
        if !self.force.is_empty() {
            return self.force[self.steps % self.force.len()];
        }
        if self.trying > 0 {
            return !self.dfl;
        }
        if self.until_try == 0 && !self.dfl && !self.dfl_promising() {
            // DFlash2 would likely be slower: no try yet
            return false;
        }
        if self.until_try == 0 && self.dfl && self.speed[1].per_step().is_some_and(|(t, _)| t >= DFL_GATE) {
            // DFlash2's blocks are landing well: no MTP try yet
            return true;
        }
        if self.until_try == 0 {
            self.trying = if self.dfl { MTP_TRY_STEPS } else { TRY_STEPS };
            // the try's own steps decide: older ones count for little
            self.speed[usize::from(!self.dfl)].scale(0.25);
            return !self.dfl;
        }
        self.dfl
    }

    /// While MTP drafts: would DFlash2 be faster, from its silent drafts
    /// and its step time (measured in this request, else the server's last
    /// measured ratio to MTP's)?
    fn dfl_promising(&self) -> bool {
        let Some((m_tok, m_sec)) = self.speed[0].per_step() else { return true };
        if shadow_every() == 0 {
            return m_tok >= MTP_GATE;
        }
        if self.dfl_guess.steps < SHADOW_MIN {
            return false;
        }
        let d_tok = self.dfl_guess.tok / self.dfl_guess.steps;
        let d_sec = match self.speed[1].per_step() {
            Some((_, s)) if self.speed[1].steps >= 1.0 => s,
            _ => m_sec * *STEP_RATIO.lock().unwrap_or_else(|e| e.into_inner()),
        };
        d_tok / d_sec > (m_tok / m_sec) * (1.0 + MARGIN)
    }

    /// The step's tokens: settle a silent draft they decide.
    fn check_shadow(&mut self, out: &[u32]) {
        self.written.extend_from_slice(out);
        if let Some((base, d)) = &self.shadow {
            let mut j = 0;
            while j < d.len() && base + j < self.written.len() && d[j] == self.written[base + j] {
                j += 1;
            }
            if j == d.len() || base + j < self.written.len() {
                self.dfl_guess.add(1 + j, 0.0);
                self.shadow = None;
            }
        }
    }

    /// After a step by `dfl` giving `n` tokens in `secs`.
    fn learn(&mut self, dfl: bool, n: usize, secs: f64) {
        if dfl {
            self.dfl_guess.add(n, 0.0);
        }
        let warming = !dfl && self.dfl && self.trying > MTP_TRY_STEPS - MTP_WARM;
        if !warming {
            self.speed[usize::from(dfl)].add(n, secs);
        }
        self.log.tokens[usize::from(dfl)] += n;
        if dfl != self.dfl {
            self.trying -= 1;
            if self.trying == 0 {
                if let (Some((_, m)), Some((_, d))) = (self.speed[0].per_step(), self.speed[1].per_step()) {
                    if m > 0.0 {
                        *STEP_RATIO.lock().unwrap_or_else(|e| e.into_inner()) = d / m;
                    }
                }
                let (cur, other) = (self.speed[usize::from(self.dfl)].rate(), self.speed[usize::from(!self.dfl)].rate());
                if let (Some(c), Some(o)) = (cur, other) {
                    if o > c * (1.0 + MARGIN) {
                        self.dfl = !self.dfl;
                        self.log.switches += 1;
                        self.gap = GAP_MIN;
                    } else {
                        self.gap = (self.gap * 2).min(GAP_MAX);
                    }
                }
                self.until_try = self.gap;
            }
        } else {
            self.until_try = self.until_try.saturating_sub(1);
        }
    }
}

impl Drafting for PickDecoder<'_> {
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if self.started {
            return Err(Error::invalid("PickDecoder::read after start"));
        }
        let (logits, hs) = self.model.forward_hidden(&mut self.st, ids, None)?;
        self.dfl_keep(ids.len())?;
        if let Some(&first) = ids.first() {
            self.flush_pending(first, false)?;
        }
        self.pending = Some((self.prompt.len(), hs));
        self.prompt.extend_from_slice(ids);
        Ok(logits)
    }

    fn start(&mut self, x: u32) -> Result<()> {
        if self.started || self.pending.is_none() {
            return Err(Error::invalid("PickDecoder::start before reading a prompt, or twice"));
        }
        self.flush_pending(x, true)?;
        self.m = self.prompt.len();
        self.x = x;
        self.started = true;
        self.log.started = true;
        self.log.prompt = self.prompt.len();
        Ok(())
    }

    fn step(&mut self) -> Result<Vec<u32>> {
        if !self.started {
            return Err(Error::invalid("PickDecoder: step before start"));
        }
        if self.ds.len() != self.st.pos() || self.m != self.st.pos() {
            return Err(Error::backend(format!("pick: drafter context {} and target {} out of step", self.ds.len(), self.st.pos())));
        }
        let dfl = self.next_dfl();
        let t = Instant::now();
        let out = if dfl { self.step_dfl()? } else { self.step_mtp()? };
        if dfl {
            // a real DFlash2 step: any silent draft is moot
            self.shadow = None;
            self.written.extend_from_slice(&out);
        } else {
            self.check_shadow(&out);
        }
        if pick_log_level() > 1 {
            eprintln!("squatchserve: pick step {} {} {} tokens {:.2} ms", self.steps, if dfl { "D" } else { "M" }, out.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        if self.force.is_empty() {
            self.learn(dfl, out.len(), t.elapsed().as_secs_f64());
        } else {
            self.log.tokens[usize::from(dfl)] += out.len();
        }
        self.steps += 1;
        self.log.last_dfl = self.dfl;
        self.log.rates = [self.speed[0].rate(), self.speed[1].rate()];
        Ok(out)
    }

    fn step_sampled(&mut self, _sampler: &mut Sampler) -> Result<Vec<u32>> {
        Err(Error::invalid("PickDecoder drafts greedy requests only"))
    }

    fn sampled(&self) -> bool {
        false
    }

    fn stats(&self) -> &SpecStats {
        &self.stats
    }

    fn set_limit(&mut self, tokens: usize) {
        let room = tokens.saturating_add(self.k_mtp.max(self.k_dfl) + 2);
        self.st.set_limit(room);
        self.ms.set_limit(room);
        self.ds.set_limit(room);
    }

    fn into_state(self: Box<Self>) -> SeqState {
        let mut st = self.st;
        st.taps = None;
        st
    }
}

/// Check helper: greedy decoding with the pick (`force`: a fixed order of
/// drafters, see `PickDecoder::force`), the prompt read in pieces of
/// `chunk`, `max_new` tokens (stops after any of `stop`). Also the tokens
/// each drafter gave (MTP, DFlash2).
#[allow(clippy::too_many_arguments)]
pub fn greedy_pick(model: &Model, dr: &DFlash2, prompt: &[u32], max_new: usize, k_mtp: usize, k_dfl: usize, chunk: usize, force: &[bool], stop: &[u32]) -> Result<(Vec<u32>, SpecStats, [usize; 2])> {
    let mut dec = PickDecoder::new(model, dr, prompt.len() + max_new + MAX_DRAFTS + 2, k_mtp, k_dfl, false)?;
    dec.force(force);
    let mut logits = Vec::new();
    for c in prompt.chunks(chunk.max(1)) {
        logits = dec.read(c)?;
    }
    let x = crate::sampling::argmax(&logits);
    let mut out = vec![x];
    if stop.contains(&x) || max_new <= 1 {
        return Ok((out, dec.stats.clone(), dec.log.tokens));
    }
    dec.start(x)?;
    'outer: while out.len() < max_new {
        for tok in dec.step()? {
            out.push(tok);
            if stop.contains(&tok) || out.len() >= max_new {
                break 'outer;
            }
        }
    }
    Ok((out, dec.stats.clone(), dec.log.tokens))
}
