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
use crate::model::{ForwardOpts, LoadOptions, Model, MtpState, SeqState, Timings};
use std::collections::VecDeque;
use crate::sampling::{Sampler, SamplingParams};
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
    /// Tokens the MTP head drafts ahead per step (0: off; needs the head
    /// loaded). Output is the same either way: drafts are only kept where
    /// the full model agrees (or, when sampling, with the matching probability).
    pub mtp_drafts: usize,
    stop_ids: Vec<u32>,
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
    /// MTP: tokens drafted and drafts kept (0, 0 without MTP).
    pub drafted: usize,
    pub accepted: usize,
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
        let room = ids.len() + req.max_tokens.min(4096);
        let mut producer = Generator::new(self, room)?;
        producer.prefill(&ids, Some(cancel))?;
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
            let id = producer.next(&mut sampler)?;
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
            drafted: producer.drafted,
            accepted: producer.accepted,
        })
    }
}

/// Turns logits into tokens for one sequence: plain decoding (one forward
/// pass per token) or, with `Engine::mtp_drafts > 0` and the MTP head
/// loaded, speculative decoding: the head drafts a few tokens, one forward
/// pass checks them all, and the state keeps only the accepted ones.
pub struct Generator<'a> {
    engine: &'a Engine,
    pub st: SeqState,
    /// logits for the next token (plain mode, or before the first token)
    logits: Vec<f32>,
    /// sampled but not yet run through the model
    unfed: Option<u32>,
    /// tokens decided but not yet returned
    ready: VecDeque<u32>,
    mtp: Option<MtpRun>,
    pub drafted: usize,
    pub accepted: usize,
}

/// Most drafts per step (the server's `--mtp` limit too).
pub const MAX_MTP_DRAFTS: usize = 4;

struct MtpRun {
    ms: MtpState,
    drafts: usize,
    /// main-model residual rows whose following token is known but which
    /// the head hasn't seen yet, from position `p0`; `next` are those tokens
    /// (the last one may still be missing: the token not sampled yet).
    rows: Option<crate::backend::Tensor>,
    p0: usize,
    next: Vec<u32>,
}

impl<'a> Generator<'a> {
    pub fn new(engine: &'a Engine, room: usize) -> Result<Generator<'a>> {
        // at most MAX_MTP_DRAFTS (the batched kernels give the same numbers
        // as one row only up to a few rows); verifying drafts may write up
        // to `drafts + 1` positions past the last token, so the caches get
        // that much extra room instead of growing (doubling) at the end
        let drafts = engine.mtp_drafts.min(MAX_MTP_DRAFTS);
        let room = room + if drafts > 0 { drafts + 1 } else { 0 };
        let st = engine.model.new_state(room)?;
        let mtp = if drafts > 0 {
            engine.model.new_mtp_state(room)?.map(|ms| MtpRun { ms, drafts, rows: None, p0: 0, next: Vec::new() })
        } else {
            None
        };
        Ok(Generator { engine, st, logits: Vec::new(), unfed: None, ready: VecDeque::new(), mtp, drafted: 0, accepted: 0 })
    }

    /// Is the MTP head drafting?
    pub fn drafting(&self) -> bool {
        self.mtp.is_some()
    }

    /// Read the prompt (in chunks of `Engine::prefill_chunk`).
    pub fn prefill(&mut self, ids: &[u32], cancel: Option<&AtomicBool>) -> Result<()> {
        let model = &self.engine.model;
        let chunk = self.engine.prefill_chunk.max(1);
        let mut start = 0;
        while start < ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Error::cancelled("request cancelled while reading the prompt"));
            }
            let end = (start + chunk).min(ids.len());
            let p0 = self.st.pos();
            let out = model.forward_ex(&mut self.st, &ids[start..end], ForwardOpts { residuals: self.mtp.is_some(), ..Default::default() }, None)?;
            self.logits = out.logits;
            if let (Some(m), Some(res)) = (self.mtp.as_mut(), out.residuals) {
                // the head sees (residual q, token q+1): every row whose next
                // token is in the prompt now; the last waits for the first sample
                let rows_known = if end < ids.len() { end - start } else { end - start - 1 };
                if rows_known > 0 {
                    let h = if rows_known == res.rows() { res.clone() } else { rows_of(model, &res, 0, rows_known)? };
                    model.mtp_forward(&mut m.ms, &h, &ids[start + 1..start + 1 + rows_known], p0)?;
                }
                if end == ids.len() {
                    m.rows = Some(rows_of(model, &res, res.rows() - 1, 1)?);
                    m.p0 = p0 + res.rows() - 1;
                    m.next.clear();
                }
            }
            start = end;
        }
        if self.logits.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        Ok(())
    }

    /// The next token.
    pub fn next(&mut self, sampler: &mut Sampler) -> Result<u32> {
        if let Some(t) = self.ready.pop_front() {
            return Ok(t);
        }
        let model = &self.engine.model;
        let Some(x) = self.unfed else {
            // the first token comes from the prompt's logits
            let id = sampler.sample(&mut self.logits);
            sampler.observe(id);
            self.unfed = Some(id);
            if let Some(m) = self.mtp.as_mut() {
                m.next.push(id);
            }
            return Ok(id);
        };
        let Some(m) = self.mtp.as_mut() else {
            self.logits = model.forward(&mut self.st, &[x], None)?;
            let id = sampler.sample(&mut self.logits);
            sampler.observe(id);
            self.unfed = Some(id);
            return Ok(id);
        };
        // Draft: the head catches up on the rows it hasn't seen (the last
        // pairs the newest main residual with x), then runs on its own.
        let rows = m.rows.take().ok_or_else(|| Error::backend("MTP: no residual rows"))?;
        let (mut dl, mut h) = model.mtp_forward(&mut m.ms, &rows, &m.next, m.p0)?;
        let x_pos = self.st.pos();
        let mut drafts = Vec::with_capacity(m.drafts);
        for j in 0..m.drafts {
            let d = crate::sampling::argmax(&dl);
            drafts.push(d);
            if j + 1 < m.drafts {
                (dl, h) = model.mtp_forward(&mut m.ms, &h, &[d], x_pos + j)?;
            }
        }
        self.drafted += drafts.len();
        // Verify all drafts in one pass.
        let mut feed = vec![x];
        feed.extend_from_slice(&drafts);
        let out = model.forward_ex(&mut self.st, &feed, ForwardOpts { all_logits: true, residuals: true, undo: true }, None)?;
        let vocab = model.cfg.vocab_size;
        let mut emitted = Vec::with_capacity(feed.len());
        for (i, &d) in drafts.iter().enumerate() {
            let t = sampler.verify_draft(&mut out.logits[i * vocab..(i + 1) * vocab].to_vec(), d);
            sampler.observe(t);
            emitted.push(t);
            if t != d {
                break;
            }
        }
        let a = emitted.iter().zip(&drafts).take_while(|(t, d)| t == d).count();
        if a == drafts.len() {
            let mut last = out.logits[drafts.len() * vocab..(drafts.len() + 1) * vocab].to_vec();
            let t = sampler.sample(&mut last);
            sampler.observe(t);
            emitted.push(t);
        }
        self.accepted += a;
        // keep x and the accepted drafts; the last emitted token is the new x
        let undo = out.undo.ok_or_else(|| Error::backend("MTP: no undo record"))?;
        model.commit(&mut self.st, undo, a + 1)?;
        let res = out.residuals.ok_or_else(|| Error::backend("MTP: no residuals"))?;
        m.rows = Some(if a + 1 == res.rows() { res } else { rows_of(model, &res, 0, a + 1)? });
        m.p0 = x_pos;
        m.next = emitted.clone();
        self.unfed = emitted.last().copied();
        let first = emitted[0];
        self.ready.extend(emitted.into_iter().skip(1));
        Ok(first)
    }
}

/// Rows `start .. start+count` of a 2-D tensor, as a new tensor.
fn rows_of(model: &Model, t: &crate::backend::Tensor, start: usize, count: usize) -> Result<crate::backend::Tensor> {
    let be = model.backend.as_ref();
    let out = be.zeros(t.dtype, &[count, t.cols()])?;
    be.copy_rows(&out, 0, t, start, count)?;
    Ok(out)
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
