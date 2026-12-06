//! Generation and scheduling.
//!
//! `Engine` owns a loaded model and its tokenizer and turns a chat request
//! into tokens. `Scheduler` puts requests in a queue and runs them one at a
//! time on a worker thread, streaming events back.
//!
//! One at a time is deliberate for this first version: it keeps the cache
//! handling simple and correct. The queue has a fixed length so a flood of
//! requests is refused instead of piling up (see `SchedulerConfig`).

use crate::chat::{self, ChatOptions, ParsedResponse, ReasoningEffort};
use crate::error::{Error, ErrorKind, Result};
use crate::json::Value;
use crate::backend::Tensor;
use crate::model::{FwdOpts, LoadOptions, Model, SeqState, Timings};
use crate::sampling::{argmax, Sampler, SamplingParams};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct Engine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub model_dir: PathBuf,
    /// Longest prompt + output we accept.
    pub max_context: usize,
    /// Prompts longer than this are run through the model in pieces.
    pub prefill_chunk: usize,
    /// Tokens the MTP head guesses ahead per step (0: off). Used for greedy
    /// requests (temperature 0, no penalties) when the head is loaded; the
    /// output is the same token for token, only faster.
    pub mtp_drafts: usize,
    stop_ids: Vec<u32>,
}

/// Greedy decoding with the MTP head: state between steps.
pub struct MtpDecoder {
    /// Drafted tokens per step.
    pub drafts: usize,
    /// The next token (chosen by the main model, not yet run through it).
    next: u32,
    /// The head's guess for the token after `next`, and its streams.
    guess: u32,
    guess_streams: Tensor,
    /// Steps taken and drafted tokens accepted (for the speed report).
    pub steps: usize,
    pub accepted: usize,
    /// Seconds in: drafting, checking (main model), rollback, the head's catch-up.
    pub seconds: [f64; 4],
    /// `SQUATCHSERVE_MTP_TIMING` was set: wait for the device after each
    /// phase so `seconds` is accurate (slower; for measuring only).
    timed: bool,
}

/// What to generate.
#[derive(Clone, Debug)]
pub struct GenRequest {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub chat: ChatOptions,
    /// None: Qwen's recommended settings for the chosen thinking mode.
    pub sampling: Option<SamplingParams>,
    pub max_tokens: usize,
    /// Extra stop strings (the text is cut before them).
    pub stop: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

/// Streamed while generating.
#[derive(Clone, Debug)]
pub enum Event {
    /// Request accepted and started (queue wait is over).
    Started { prompt_tokens: usize, effort: ReasoningEffort },
    /// New text. `reasoning` is true while the model is still thinking.
    Text { text: String, reasoning: bool },
    Done(GenResult),
    Error(Error),
}

#[derive(Clone, Debug)]
pub struct GenResult {
    pub prompt_tokens: usize,
    pub output_ids: Vec<u32>,
    pub parsed: ParsedResponse,
    pub finish: FinishReason,
    pub effort: ReasoningEffort,
    /// Seconds to the first generated token (prompt reading).
    pub ttft: f64,
    /// Seconds spent generating after the first token.
    pub decode_seconds: f64,
}

impl Engine {
    pub fn load(dir: &Path, backend: Arc<dyn crate::backend::Backend>, opts: &LoadOptions) -> Result<Engine> {
        let model = Model::load(dir, backend, opts)?;
        let tokenizer = Tokenizer::from_dir(dir)?;
        if tokenizer.vocab_size() != model.cfg.vocab_size {
            return Err(Error::model(format!(
                "tokenizer has {} tokens but the model expects {}",
                tokenizer.vocab_size(),
                model.cfg.vocab_size
            )));
        }
        let mut stop_ids = Vec::new();
        for s in [chat::IM_END, "<|endoftext|>"] {
            if let Some(id) = tokenizer.special_id(s) {
                stop_ids.push(id);
            }
        }
        Ok(Engine {
            max_context: 262_144,
            prefill_chunk: 2048,
            mtp_drafts: 0,
            model,
            tokenizer,
            model_dir: dir.to_path_buf(),
            stop_ids,
        })
    }

    /// Prompt token ids for a request (also used by the tests).
    pub fn prompt_ids(&self, req: &GenRequest) -> Result<(Vec<u32>, ReasoningEffort)> {
        let (segs, effort) = chat::encode(&req.messages, req.tools.as_deref(), &req.chat)?;
        Ok((chat::to_tokens(&self.tokenizer, &segs), effort))
    }

    /// Run the model on prompt ids and return the last logits.
    pub fn prefill(&self, st: &mut crate::model::SeqState, ids: &[u32], timings: Option<&mut Timings>) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        let mut t = Timings::default();
        let want = timings.is_some();
        for chunk in ids.chunks(self.prefill_chunk.max(1)) {
            logits = self.model.forward(st, chunk, if want { Some(&mut t) } else { None })?;
        }
        if logits.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        if let Some(acc) = timings {
            acc.add(&t);
        }
        Ok(logits)
    }

    /// Read the prompt and set up MTP drafting: the head reads the prompt too
    /// (each position with the token after it). Returns the decoder; the
    /// first generated token is its `next()`.
    pub fn prefill_mtp(&self, st: &mut SeqState, ids: &[u32], drafts: usize, cancel: &AtomicBool) -> Result<MtpDecoder> {
        if ids.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        if drafts == 0 || self.model.mtp.is_none() {
            return Err(Error::invalid("MTP drafting needs the MTP head and at least one draft"));
        }
        if !st.tokens.is_empty() {
            return Err(Error::invalid("MTP drafting starts from a fresh state"));
        }
        self.model.enable_mtp(st)?;
        let chunk = self.prefill_chunk.max(1);
        let opts = FwdOpts { streams: true, ..Default::default() };
        let mut start = 0;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::cancelled("request cancelled while reading the prompt"));
            }
            let end = (start + chunk).min(ids.len());
            let out = self.model.forward_ext(st, &ids[start..end], None, opts)?;
            let streams = out.streams.ok_or_else(|| Error::backend("no streams"))?;
            if end < ids.len() {
                self.model.mtp_forward(st, &ids[start + 1..end + 1], &streams)?;
                start = end;
                continue;
            }
            let next = argmax(&out.logits);
            let mut toks = ids[start + 1..].to_vec();
            toks.push(next);
            let (lg, hs) = self.model.mtp_forward(st, &toks, &streams)?;
            return Ok(MtpDecoder { drafts, next, guess: argmax(&lg), guess_streams: self.last_row(&hs)?, steps: 0, accepted: 0, seconds: [0.0; 4], timed: std::env::var_os("SQUATCHSERVE_MTP_TIMING").is_some() });
        }
    }

    fn last_row(&self, t: &Tensor) -> Result<Tensor> {
        let be = self.model.backend.as_ref();
        let row = be.zeros(t.dtype, &[1, t.cols()])?;
        be.copy_rows(&row, 0, t, t.rows() - 1, 1)?;
        Ok(row)
    }

    /// One greedy MTP step: the head drafts `drafts` tokens, the main model
    /// checks `next` and the drafts in one pass, and keeps the drafts up to
    /// the first one it would not have chosen itself. Returns the tokens now
    /// final (`next` and the accepted drafts, in order) — exactly the tokens
    /// plain greedy decoding gives.
    pub fn mtp_step(&self, st: &mut SeqState, dec: &mut MtpDecoder) -> Result<Vec<u32>> {
        let m = &self.model;
        let k = dec.drafts.max(1);
        let p = st.pos();
        let timed = dec.timed;
        let mut clock = Instant::now();
        let mut lap = |i: usize, dec: &mut MtpDecoder| {
            if timed {
                let _ = m.backend.synchronize();
                dec.seconds[i] += clock.elapsed().as_secs_f64();
                clock = Instant::now();
            }
        };
        let mut drafts = vec![dec.guess];
        let mut hs = dec.guess_streams.clone();
        while drafts.len() < k {
            let (lg, h) = m.mtp_forward(st, &[*drafts.last().expect("a draft")], &hs)?;
            drafts.push(argmax(&lg));
            hs = h;
        }
        lap(0, dec);
        let mut ids = Vec::with_capacity(k + 1);
        ids.push(dec.next);
        ids.extend_from_slice(&drafts);
        let out = m.forward_ext(st, &ids, None, FwdOpts { all_logits: true, streams: true, replay: true })?;
        let vocab = m.cfg.vocab_size;
        let best: Vec<u32> = out.logits.chunks_exact(vocab).map(argmax).collect();
        let mut a = 0;
        while a < k && best[a] == drafts[a] {
            a += 1;
        }
        lap(1, dec);
        m.rollback(st, out.replay.ok_or_else(|| Error::backend("no replay"))?, a + 1)?;
        lap(2, dec);
        // the head's guesses beyond `p` were made from its own streams: redo
        // them from the main model's, for the accepted tokens and the new one
        st.mtp_truncate(p);
        let streams = out.streams.ok_or_else(|| Error::backend("no streams"))?;
        let kept = if a == k {
            streams
        } else {
            let be = m.backend.as_ref();
            let t = be.zeros(streams.dtype, &[a + 1, streams.cols()])?;
            be.copy_rows(&t, 0, &streams, 0, a + 1)?;
            t
        };
        let mut toks = drafts[..a].to_vec();
        toks.push(best[a]);
        let (lg, h) = m.mtp_forward(st, &toks, &kept)?;
        lap(3, dec);
        let mut done = vec![dec.next];
        done.extend_from_slice(&drafts[..a]);
        dec.next = best[a];
        dec.guess = argmax(&lg);
        dec.guess_streams = self.last_row(&h)?;
        dec.steps += 1;
        dec.accepted += a;
        Ok(done)
    }

    /// Generate, calling `on_event` as text arrives. `cancel` stops early.
    /// Check a request before it is queued: the chat renders, the prompt
    /// fits, the sampling settings are valid. Returns the prompt ids.
    pub fn check(&self, req: &GenRequest) -> Result<(Vec<u32>, ReasoningEffort)> {
        let (ids, effort) = self.prompt_ids(req)?;
        if ids.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        if req.max_tokens == 0 {
            return Err(Error::invalid("max_tokens must be at least 1"));
        }
        if ids.len().checked_add(req.max_tokens).is_none_or(|t| t > self.max_context) {
            return Err(Error::limit(format!(
                "prompt ({} tokens) plus max_tokens ({}) is more than this server's context limit of {} tokens",
                ids.len(),
                req.max_tokens,
                self.max_context
            )));
        }
        if let Some(p) = &req.sampling {
            p.validate()?;
        }
        Ok((ids, effort))
    }

    /// Generate, calling `on_event` as text arrives. `cancel` stops early.
    ///
    /// Streaming rules: reasoning text is sent as reasoning; once a
    /// `<tool_call>` token appears, nothing more is streamed as content (the
    /// parsed tool calls come with the result); text that might be the start
    /// of a stop string is held back until it is known not to be.
    pub fn generate(&self, req: &GenRequest, cancel: &AtomicBool, on_event: &mut dyn FnMut(Event)) -> Result<GenResult> {
        let (ids, effort) = self.check(req)?;
        let params = req.sampling.clone().unwrap_or_else(|| SamplingParams::for_thinking(effort.thinking()));
        on_event(Event::Started { prompt_tokens: ids.len(), effort });
        let t0 = Instant::now();
        // room for the prompt and a first stretch of output; the caches grow if needed
        // greedy requests can use the MTP head: same tokens, fewer passes
        let pure_greedy = params.temperature == 0.0 && params.repetition_penalty == 1.0 && params.presence_penalty == 0.0 && params.frequency_penalty == 0.0;
        // (checking drafts writes up to drafts + 1 positions past the last token)
        let headroom = if pure_greedy && self.mtp_drafts > 0 && self.model.mtp.is_some() { self.mtp_drafts + 1 } else { 0 };
        let mut st = self.model.new_state(ids.len() + req.max_tokens.min(4096) + headroom)?;
        let mut mtp = None;
        let mut pending: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        // read the prompt in chunks, stopping early if the request is cancelled
        let mut logits = Vec::new();
        if pure_greedy && self.mtp_drafts > 0 && self.model.mtp.is_some() {
            mtp = Some(self.prefill_mtp(&mut st, &ids, self.mtp_drafts, cancel)?);
        } else {
            for chunk in ids.chunks(self.prefill_chunk.max(1)) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error::cancelled("request cancelled while reading the prompt"));
                }
                logits = self.model.forward(&mut st, chunk, None)?;
            }
        }
        let ttft = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut sampler = Sampler::new(params);
        let think_c = self.tokenizer.special_id(chat::THINK_C);
        let tool_o = self.tokenizer.special_id(chat::TOOL_CALL_O);
        let mut reasoning = effort.thinking();
        let mut in_tools = false;
        let mut out: Vec<u32> = Vec::new();
        let mut dec = StreamDecoder::default();
        // content decoded but not yet sent (may be the start of a stop string)
        let mut held = String::new();
        let mut finish = FinishReason::Length;
        while out.len() < req.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish = FinishReason::Cancelled;
                break;
            }
            let id = match mtp.as_mut() {
                Some(dec) => {
                    if pending.is_empty() {
                        pending.extend(self.mtp_step(&mut st, dec)?);
                    }
                    pending.pop_front().expect("an MTP step gives at least one token")
                }
                None => sampler.sample(&mut logits),
            };
            sampler.observe(id);
            out.push(id);
            if self.stop_ids.contains(&id) {
                finish = FinishReason::Stop;
                break;
            }
            if reasoning {
                if Some(id) == think_c {
                    let rest = dec.finish();
                    if !rest.is_empty() {
                        on_event(Event::Text { text: rest, reasoning: true });
                    }
                    reasoning = false;
                } else if !self.tokenizer.is_special(id) {
                    let piece = dec.push(&self.tokenizer, id);
                    if !piece.is_empty() {
                        on_event(Event::Text { text: piece, reasoning: true });
                    }
                }
            } else if !in_tools {
                if Some(id) == tool_o {
                    in_tools = true;
                } else {
                    held.push_str(&dec.push(&self.tokenizer, id));
                    if let Some(cut) = req.stop.iter().filter_map(|s| held.find(s.as_str())).min() {
                        held.truncate(cut);
                        if !held.is_empty() {
                            on_event(Event::Text { text: std::mem::take(&mut held), reasoning: false });
                        }
                        dec = StreamDecoder::default(); // drop bytes after the stop string
                        finish = FinishReason::Stop;
                        break;
                    }
                    // send all but a tail that could still begin a stop string
                    let mut keep = 0;
                    for s in &req.stop {
                        for k in (1..s.len().min(held.len() + 1)).rev() {
                            if held.is_char_boundary(held.len() - k) && s.starts_with(&held[held.len() - k..]) {
                                keep = keep.max(k);
                                break;
                            }
                        }
                    }
                    let send_to = held.len() - keep;
                    if send_to > 0 {
                        let tail = held.split_off(send_to);
                        on_event(Event::Text { text: std::mem::replace(&mut held, tail), reasoning: false });
                    }
                }
            }
            if out.len() >= req.max_tokens {
                break;
            }
            if mtp.is_none() {
                logits = self.model.forward(&mut st, &[id], None)?;
            }
        }
        if !in_tools {
            held.push_str(&dec.finish());
            if !held.is_empty() {
                on_event(Event::Text { text: held, reasoning });
            }
        }
        // Parse: a thinking prompt pre-fills "<think>", so put it back in front.
        let mut body = Vec::with_capacity(out.len() + 1);
        if effort.thinking() {
            if let Some(t) = self.tokenizer.special_id(chat::THINK_O) {
                body.push(t);
            }
        }
        body.extend_from_slice(&out);
        let mut parsed = chat::parse_response(&self.tokenizer, &body);
        if !req.stop.is_empty() {
            if let Some(content) = parsed.content.as_mut() {
                if let Some(cut) = req.stop.iter().filter_map(|s| content.find(s.as_str())).min() {
                    content.truncate(cut);
                }
            }
        }
        Ok(GenResult {
            prompt_tokens: ids.len(),
            output_ids: out,
            parsed,
            finish,
            effort,
            ttft,
            decode_seconds: t1.elapsed().as_secs_f64(),
        })
    }
}

// ---------------------------------------------------------------- scheduler

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Requests allowed to wait (not counting the one running).
    pub max_queue: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig { max_queue: 32 }
    }
}

struct Job {
    req: GenRequest,
    cancel: Arc<AtomicBool>,
    tx: SyncSender<Event>,
}

/// A handle to a submitted request.
pub struct Submission {
    pub events: Receiver<Event>,
    /// Set to stop the request (e.g. the client went away).
    pub cancel: Arc<AtomicBool>,
}

/// How long the engine waits for a client to take streamed text before
/// giving up on that request (a client that stops reading must not stall
/// everyone else).
const SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Runs requests one at a time on its own thread.
pub struct Scheduler {
    tx: Mutex<Option<SyncSender<Job>>>,
    waiting: Arc<AtomicUsize>,
    cfg: SchedulerConfig,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Set when shutting down: queued jobs are dropped, the running one stops.
    closing: Arc<AtomicBool>,
    current: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    engine: Arc<Engine>,
}

/// Send an event, waiting at most SEND_TIMEOUT for room. False = give up.
fn send_bounded(tx: &SyncSender<Event>, mut e: Event) -> bool {
    let deadline = Instant::now() + SEND_TIMEOUT;
    loop {
        match tx.try_send(e) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
            Err(mpsc::TrySendError::Full(back)) => {
                if Instant::now() >= deadline {
                    return false;
                }
                e = back;
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
}

impl Scheduler {
    pub fn start(engine: Arc<Engine>, cfg: SchedulerConfig) -> Scheduler {
        let (tx, rx) = mpsc::sync_channel::<Job>(cfg.max_queue.max(1));
        let waiting = Arc::new(AtomicUsize::new(0));
        let closing = Arc::new(AtomicBool::new(false));
        let current: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let (w, cl, cur) = (waiting.clone(), closing.clone(), current.clone());
        let engine_ref = engine.clone();
        let worker = std::thread::Builder::new()
            .name("squatchserve-engine".into())
            .spawn(move || {
                for job in rx {
                    w.fetch_sub(1, Ordering::SeqCst);
                    if cl.load(Ordering::SeqCst) {
                        let _ = job.tx.try_send(Event::Error(Error::cancelled("the model was unloaded")));
                        continue;
                    }
                    if job.cancel.load(Ordering::Relaxed) {
                        continue;
                    }
                    if let Ok(mut c) = cur.lock() {
                        *c = Some(job.cancel.clone());
                    }
                    let tx = job.tx.clone();
                    let mut send = |e: Event| {
                        // A client that left, or stopped reading: stop work.
                        if !send_bounded(&tx, e) {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.generate(&job.req, &job.cancel, &mut send)));
                    let ev = match result {
                        Ok(Ok(r)) => Event::Done(r),
                        Ok(Err(e)) => Event::Error(e),
                        Err(_) => Event::Error(Error::backend("the engine failed while generating (internal error)")),
                    };
                    let _ = send_bounded(&job.tx, ev);
                    if let Ok(mut c) = cur.lock() {
                        *c = None;
                    }
                }
            })
            .expect("spawn engine thread");
        Scheduler { tx: Mutex::new(Some(tx)), waiting, cfg, worker: Mutex::new(Some(worker)), closing, current, engine: engine_ref }
    }

    /// Check a request (chat renders, fits the context) and queue it.
    /// Refused (ErrorKind::Limit) when the queue is full.
    pub fn submit(&self, req: GenRequest) -> Result<Submission> {
        self.engine.check(&req)?;
        let (etx, erx) = mpsc::sync_channel(256);
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = self.tx.lock().unwrap_or_else(|p| p.into_inner());
        let tx = guard.as_ref().ok_or_else(|| Error::cancelled("the server is shutting down"))?;
        self.waiting.fetch_add(1, Ordering::SeqCst);
        match tx.try_send(Job { req, cancel: cancel.clone(), tx: etx }) {
            Ok(()) => Ok(Submission { events: erx, cancel }),
            Err(mpsc::TrySendError::Full(_)) => {
                self.waiting.fetch_sub(1, Ordering::SeqCst);
                Err(Error::new(ErrorKind::Limit, format!("too many requests waiting ({}); try again shortly", self.cfg.max_queue)))
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.waiting.fetch_sub(1, Ordering::SeqCst);
                Err(Error::backend("the engine thread has stopped"))
            }
        }
    }

    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }

    /// Stop taking requests, cancel the running one and everything queued,
    /// and wait for the worker to finish.
    pub fn shutdown(&self) {
        self.closing.store(true, Ordering::SeqCst);
        if let Ok(c) = self.current.lock() {
            if let Some(flag) = c.as_ref() {
                flag.store(true, Ordering::SeqCst);
            }
        }
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Ok(mut w) = self.worker.lock() {
            if let Some(h) = w.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}
