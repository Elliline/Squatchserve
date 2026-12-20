//! Generation and scheduling.
//!
//! `Engine` owns a loaded model and its tokenizer and turns a chat request
//! into tokens. `Scheduler` puts requests in a queue and runs them on a
//! worker thread, streaming events back: up to `max_batch` (8) running
//! requests are decoded together, each with its own caches, on backends
//! where that gives each row exactly what it gets alone (CUDA); elsewhere
//! one at a time. A request running alone drafts with the MTP head.
//! The queue has a fixed length so a flood of requests is refused instead of
//! piling up (see `SchedulerConfig`).

use crate::dflash::{DFlash2, DFlashDecoder};
use crate::spec::{self, Drafting, MtpDecoder, MtpOptions};
use crate::chat::{self, ChatOptions, ParsedResponse, ReasoningEffort};
use crate::error::{Error, ErrorKind, Result};
use crate::json::Value;
use crate::model::{LoadOptions, Model, SeqState, Timings};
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
    /// Tokens the MTP head drafts ahead per step for greedy requests
    /// (temperature 0, no penalties; 0: off; needs the head loaded). The
    /// output is the same token for token, only faster. Defaults per backend
    /// (`spec::default_drafts`), SQUATCHSERVE_MTP overrides ("aN": adaptive).
    /// A request drafts only while it runs alone (see `Scheduler`), and at
    /// most `Backend::invariant_rows() - 1` tokens per step.
    pub mtp_drafts: usize,
    /// Greedy requests: choose 0 to `mtp_drafts` drafts step by step (see
    /// `MtpOptions::adaptive`; sampled ones: `mtp_adaptive_sampled`);
    /// default per backend (`spec::default_adaptive`), SQUATCHSERVE_MTP
    /// overrides.
    pub mtp_adaptive: bool,
    /// Drafts per step for sampled requests (temperature, top-p/k, min-p,
    /// penalties; 0: off), checked by speculative sampling
    /// (`speculative::check`), so the output has exactly the plain sampling
    /// distribution. Only for requests with top_k 1-1023 (others are decoded
    /// plainly). A seeded request is reproducible for a given setting, but
    /// drafting uses the random numbers differently, so the same seed gives a
    /// different (equally likely) reply with drafting on than off. Defaults
    /// per backend; SQUATCHSERVE_MTP_SAMPLED overrides.
    pub mtp_drafts_sampled: usize,
    /// Adaptive drafting for sampled requests (as `mtp_adaptive` for greedy
    /// ones); default per backend, SQUATCHSERVE_MTP_SAMPLED=aN overrides.
    pub mtp_adaptive_sampled: bool,
    /// Which drafter a request running alone uses (SQUATCHSERVE_DRAFTER:
    /// off, mtp, dflash2 or auto; unset: see `Engine::load`, MTP unless the
    /// DFlash2 folder is given).
    pub drafter: DrafterKind,
    /// Sampled requests draft with MTP although `drafter` is DFlash2: set
    /// only when DFlash2 was chosen by default on Vulkan and no sampled
    /// DFlash2 block was asked for (SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED), so
    /// sampled requests keep the MTP drafting they had before. Fixed at
    /// load: clear it when setting `dflash_drafts_sampled` afterwards.
    pub dflash_sampled_by_mtp: bool,
    /// The DFlash2 block drafter, when loaded (SQUATCHSERVE_DFLASH2 = its
    /// folder), and its drafts per step for greedy and sampled requests
    /// (block size - 1; SQUATCHSERVE_DFLASH2_BLOCK, _BLOCK_SAMPLED; 0 =
    /// off for those requests).
    pub dflash: Option<DFlash2>,
    pub dflash_drafts: usize,
    pub dflash_drafts_sampled: usize,
    stop_ids: Vec<u32>,
}

/// The drafter setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    Off,
    Mtp,
    DFlash2,
    /// Chosen per request from its last user message: DFlash2 when it
    /// looks like a code request (`looks_like_code`), else MTP. Either way
    /// the output is exactly what plain decoding gives; only speed
    /// differs. Outside a request (`Generator`, tests) it means MTP.
    Auto,
}

impl DrafterKind {
    pub fn parse(v: &str) -> std::result::Result<DrafterKind, String> {
        match v.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Ok(DrafterKind::Off),
            "mtp" | "" => Ok(DrafterKind::Mtp),
            "dflash2" | "dflash" => Ok(DrafterKind::DFlash2),
            "auto" => Ok(DrafterKind::Auto),
            o => Err(format!("drafter must be off, mtp, dflash2 or auto, not {o:?}")),
        }
    }
}

/// Drafts per step (block size - 1) from a block-size setting, or from the
/// block size `default` when unset (0 = off either way).
fn dflash_block_env(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name).ok().filter(|v| !v.trim().is_empty()) {
        // (a block size, like the setting: it used to be taken as drafts,
        // one too many; drafts are capped at MAX_DRAFTS = 7 and
        // invariant_rows - 1, so a default of 8 gives the same either way)
        None => Ok(default.saturating_sub(1)),
        Some(v) if v.trim() == "0" || v.trim().eq_ignore_ascii_case("off") => Ok(0),
        Some(v) => match v.trim().parse::<usize>() {
            Ok(b) if (2..=spec::MAX_DRAFTS + 1).contains(&b) => Ok(b - 1),
            _ => Err(Error::invalid(format!("{name} must be a block size of 2-{} or off, not {v:?}", spec::MAX_DRAFTS + 1))),
        },
    }
}

/// DFlash2 block size unless set: measured best on Sparky (see
/// docs/dflash2.md); sampled drafting off until measured to pay.
pub const DFLASH2_DEFAULT_BLOCK: usize = 8;

/// The default DFlash2 block size for a backend: `DFLASH2_DEFAULT_BLOCK`
/// everywhere now. Metal's was 4 (applied as 4 drafts before the fix in
/// `dflash_block_env`) until the Studio measured block 8 faster for code
/// than block 4 (178 against 161 tok/s, studio-speed-6); Metal's default
/// drafter sends chat to MTP, which beat blocks 4 and 8 there.
pub fn dflash2_default_block(_backend: &str) -> usize {
    DFLASH2_DEFAULT_BLOCK
}

/// The drafter when SQUATCHSERVE_DRAFTER is unset, from the backend, whether
/// the model was loaded from a GGUF file and whether the DFlash2 folder is
/// given. With the folder:
/// - CUDA: DFlash2 (faster than MTP for chat and code on Sparky,
///   2026-12-14);
/// - Metal: auto (on the Mac Studio, 2026-12-15, DFlash2 was much
///   faster for code but only even with MTP on long chat replies);
/// - Vulkan and ROCm with a GGUF file: auto, MTP for chat and DFlash2
///   for code (Halo, UD-Q4_K_M, 2026-12-15: Vulkan chat 63.0 MTP vs
///   54.6 DFlash2, code 90.0 DFlash2 vs 71.4 MTP; ROCm the same way;
///   the owner's choice, 2026-12-16; with MTP's cut draft head,
///   2026-12-18: chat 66.9 MTP vs 54.4 DFlash2, code 90.2 DFlash2 vs
///   76.6 MTP, so the choice holds);
/// - Vulkan otherwise: DFlash2 (faster than MTP for chat and code on
///   Halo with the FP8 files, 2026-12-15);
/// - ROCm otherwise: MTP (DFlash2 only ties MTP on chat there).
/// No folder: MTP
pub fn default_drafter(backend: &str, gguf: bool, dflash2_folder: bool) -> DrafterKind {
    if !dflash2_folder {
        return DrafterKind::Mtp;
    }
    match (backend, gguf) {
        ("cuda", _) => DrafterKind::DFlash2,
        ("metal", _) | ("vulkan" | "rocm", true) => DrafterKind::Auto,
        ("vulkan", false) => DrafterKind::DFlash2,
        _ => DrafterKind::Mtp,
    }
}

/// Whether a request looks like a code request, from the text of its last
/// user message: a code fence, or a word or phrase that asks for or shows
/// code. Only speed depends on it (see `DrafterKind::Auto`): a wrong guess
/// gives the same output, at MTP's speed for code or about MTP's for chat.
pub fn looks_like_code(req: &GenRequest) -> bool {
    let Some(last) = req.messages.iter().rev().find(|m| m.get("role").and_then(Value::as_str) == Some("user")) else { return false };
    let mut text = String::new();
    match last.get("content") {
        Some(c) if c.as_str().is_some() => text.push_str(c.as_str().unwrap_or("")),
        Some(c) => {
            for part in c.as_array().into_iter().flatten() {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                    text.push('\n');
                }
            }
        }
        None => {}
    }
    let t = text.to_ascii_lowercase();
    if t.contains("```") {
        return true;
    }
    // phrases matched anywhere; words matched whole (letters around them
    // don't count as part of them)
    const PHRASES: [&str; 14] = [
        "def ", "fn ", "#include", "import ", "function(", "console.log", "println!", "select *", "unit test", "stack trace", "traceback", "segfault", "c++", "c#",
    ];
    // and words starting with these (programming, codebases, refactoring);
    // plurals match WORDS through one trailing 's', versions ("python3")
    // through trailing digits
    const STEMS: [&str; 6] = ["programmer", "programming", "programmab", "codebase", "refactor", "debugg"];
    const WORDS: [&str; 36] = [
        "code", "coding", "python", "javascript", "typescript", "rust", "golang", "java", "kotlin", "swift", "sql", "regex", "bash", "shell", "script",
        "html", "css", "json", "yaml", "function", "functions", "method", "class", "compile", "compiler", "compiling", "debug", "bug", "implement", "implementing", "classes",
        "algorithm", "program", "api", "cli", "repo",
    ];
    if PHRASES.iter().any(|p| t.contains(p)) {
        return true;
    }
    t.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
        let base = w.trim_end_matches(|c: char| c.is_ascii_digit());
        WORDS.contains(&base) || WORDS.contains(&base.strip_suffix('s').unwrap_or(base)) || STEMS.iter().any(|s| w.starts_with(s))
    })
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
    /// Drafting steps run (0 without drafting).
    pub draft_steps: usize,
    /// Drafting (MTP or DFlash2) while the request ran alone, start to end:
    /// the decoder's own counts (each draft position checked and kept,
    /// seconds drafting and verifying); None otherwise (also when it was
    /// switched to plain decoding when other requests joined).
    pub spec: Option<crate::spec::SpecStats>,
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
        let (greedy, sampled) = spec::default_drafts(model.backend.name());
        let adaptive = spec::default_adaptive(model.backend.name());
        let (mut mtp_drafts, mut mtp_adaptive, mut mtp_drafts_sampled, mut mtp_adaptive_sampled) = (greedy, adaptive, sampled, adaptive);
        if let Some(o) = MtpOptions::from_env() {
            mtp_drafts = o.as_ref().map_or(0, |o| o.max_drafts);
            mtp_adaptive = o.is_some_and(|o| o.adaptive);
        }
        if let Some((n, a)) = spec::sampled_drafts_from_env() {
            (mtp_drafts_sampled, mtp_adaptive_sampled) = (n, a);
        }
        let chosen = std::env::var("SQUATCHSERVE_DRAFTER").ok().filter(|v| !v.trim().is_empty());
        let asked_dflash = chosen.as_deref().is_some_and(|v| DrafterKind::parse(v) == Ok(DrafterKind::DFlash2));
        let defaulted = chosen.is_none();
        let mut drafter = match chosen {
            Some(v) => DrafterKind::parse(&v).map_err(Error::invalid)?,
            None => default_drafter(model.backend.name(), model.gguf, std::env::var("SQUATCHSERVE_DFLASH2").is_ok_and(|v| !v.trim().is_empty())),
        };
        let dflash_drafts = dflash_block_env("SQUATCHSERVE_DFLASH2_BLOCK", dflash2_default_block(model.backend.name()))?;
        let dflash_drafts_sampled = dflash_block_env("SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED", 0)?;
        let dflash = match std::env::var("SQUATCHSERVE_DFLASH2").ok().filter(|v| !v.trim().is_empty()) {
            // loaded whenever its folder is given (as before), so a drafter
            // can be switched to later; a mistyped setting is an error; a drafter that doesn't fit the
            // model is skipped unless it was asked for
            Some(d) => match DFlash2::load(Path::new(d.trim()), &model, crate::dflash::tap_from_env().map_err(Error::invalid)?) {
                Ok(dr) => Some(dr),
                Err(e) if asked_dflash || e.kind == crate::error::ErrorKind::Invalid => return Err(e),
                Err(e) => {
                    if matches!(drafter, DrafterKind::DFlash2 | DrafterKind::Auto) {
                        drafter = DrafterKind::Mtp;
                    }
                    let plain = if drafter == DrafterKind::Mtp && model.mtp.is_none() { " (no MTP head: plain decoding)" } else { "" };
                    eprintln!("squatchserve: DFlash2 drafter not loaded ({}): {}; drafter: {drafter:?}{plain}", d.trim(), e.message);
                    None
                }
            },
            None if drafter == DrafterKind::DFlash2 => return Err(Error::invalid("SQUATCHSERVE_DRAFTER=dflash2 needs SQUATCHSERVE_DFLASH2 (the drafter's folder)")),
            // auto without the drafter: always MTP
            None if drafter == DrafterKind::Auto => {
                eprintln!("squatchserve: SQUATCHSERVE_DRAFTER=auto without SQUATCHSERVE_DFLASH2: MTP for every request");
                drafter = DrafterKind::Mtp;
                None
            }
            None => None,
        };
        let dflash_sampled_by_mtp = defaulted && drafter == DrafterKind::DFlash2 && model.backend.name() == "vulkan" && dflash_drafts_sampled == 0;
        Ok(Engine {
            drafter,
            dflash_sampled_by_mtp,
            dflash,
            dflash_drafts,
            dflash_drafts_sampled,
            max_context: 262_144,
            prefill_chunk: 2048,
            mtp_drafts,
            mtp_adaptive,
            mtp_drafts_sampled,
            mtp_adaptive_sampled,
            model,
            tokenizer,
            model_dir: dir.to_path_buf(),
            stop_ids,
        })
    }

    /// How a request with these sampling settings drafts while it runs
    /// alone (None: plain decoding): greedy requests use `mtp_drafts`,
    /// others `mtp_drafts_sampled` (only with top_k 1-1023, see
    /// `spec::sampled_drafting_ok`). At most `Backend::invariant_rows() - 1`
    /// per step, so the checking batch computes what one token at a time
    /// would: greedy output stays identical, sampled output keeps exactly
    /// the plain sampling distribution.
    pub fn drafts_for(&self, p: &SamplingParams) -> Option<MtpOptions> {
        self.drafts_for_kind(self.drafter_outside_requests(), p)
    }

    /// The engine's drafter outside a request (`auto` means MTP there).
    fn drafter_outside_requests(&self) -> DrafterKind {
        match self.drafter {
            DrafterKind::Auto => DrafterKind::Mtp,
            k => k,
        }
    }

    /// The drafter a request with sampling `p` uses: the engine's, or for
    /// `auto` DFlash2 first when the request looks like code, else MTP
    /// first, taking the other when the first wouldn't draft this request
    /// (e.g. DFlash2 for sampled requests, MTP with no head) and it would.
    pub fn drafter_for(&self, req: &GenRequest, p: &SamplingParams) -> DrafterKind {
        if self.drafter != DrafterKind::Auto {
            return self.drafter;
        }
        let (first, second) = if looks_like_code(req) { (DrafterKind::DFlash2, DrafterKind::Mtp) } else { (DrafterKind::Mtp, DrafterKind::DFlash2) };
        if self.drafts_for_kind(first, p).is_none() && self.drafts_for_kind(second, p).is_some() {
            second
        } else {
            first
        }
    }

    /// With `auto`, a greedy request whose drafter can be either picks
    /// it while it writes (`pick::PickDecoder`; SQUATCHSERVE_PICK=0: off):
    /// MTP's and DFlash2's drafts per step. Not for adaptive MTP drafting.
    pub fn pick_drafts(&self, p: &SamplingParams) -> Option<(usize, usize)> {
        if self.drafter != DrafterKind::Auto || !crate::pick::pick_on() || !spec::plain_greedy(p) || self.dflash.is_none() {
            return None;
        }
        let m = self.drafts_for_kind(DrafterKind::Mtp, p)?;
        let d = self.drafts_for_kind(DrafterKind::DFlash2, p)?;
        (!m.adaptive && !m.sampled && !d.sampled).then_some((m.max_drafts, d.max_drafts))
    }

    /// `drafts_for` with the drafter `kind` (not `Auto`).
    fn drafts_for_kind(&self, kind: DrafterKind, p: &SamplingParams) -> Option<MtpOptions> {
        if self.model.dumping() {
            return None;
        }
        let cap = self.model.backend.invariant_rows().saturating_sub(1).min(spec::MAX_DRAFTS);
        let greedy = spec::plain_greedy(p);
        match kind {
            DrafterKind::Off => return None,
            // sampled requests keep MTP (see `dflash_sampled_by_mtp`)
            DrafterKind::DFlash2 if !greedy && self.dflash_sampled_by_mtp => {
                if self.model.mtp.is_none() {
                    return None;
                }
            }
            DrafterKind::DFlash2 => {
                let dr = self.dflash.as_ref()?;
                let n = if greedy {
                    self.dflash_drafts
                } else if spec::sampled_drafting_ok(p) {
                    self.dflash_drafts_sampled
                } else {
                    0
                };
                let n = n.min(cap).min(dr.cfg.block_size - 1);
                return (n > 0).then(|| MtpOptions { max_drafts: n, adaptive: false, sampled: !greedy });
            }
            DrafterKind::Mtp | DrafterKind::Auto if self.model.mtp.is_none() => return None,
            DrafterKind::Mtp | DrafterKind::Auto => {}
        }
        let n = if greedy {
            self.mtp_drafts
        } else if spec::sampled_drafting_ok(p) {
            self.mtp_drafts_sampled
        } else {
            0
        };
        let n = n.min(cap);
        let adaptive = if greedy { self.mtp_adaptive } else { self.mtp_adaptive_sampled };
        (n > 0).then(|| MtpOptions { max_drafts: n, adaptive, sampled: !greedy })
    }

    /// The drafter for one sequence with these drafting settings (from
    /// `drafts_for`, or chosen by a test): the DFlash2 drafter when it is
    /// the engine's drafter (for sampled requests only without
    /// `dflash_sampled_by_mtp`), else the MTP head.
    pub fn new_drafter(&self, room: usize, o: &MtpOptions) -> Result<Box<dyn Drafting + '_>> {
        self.new_drafter_kind(self.drafter_outside_requests(), room, o)
    }

    /// `new_drafter` for the drafter `kind`.
    fn new_drafter_kind(&self, kind: DrafterKind, room: usize, o: &MtpOptions) -> Result<Box<dyn Drafting + '_>> {
        Ok(match (kind, &self.dflash) {
            (DrafterKind::DFlash2, _) if o.sampled && self.dflash_sampled_by_mtp => Box::new(MtpDecoder::new(&self.model, room + o.max_drafts + 2, o)?),
            (DrafterKind::DFlash2, Some(dr)) => Box::new(DFlashDecoder::new(&self.model, dr, room + o.max_drafts + 2, o.max_drafts, o.sampled)?),
            (DrafterKind::DFlash2, None) => return Err(Error::invalid("the DFlash2 drafter isn't loaded")),
            _ => Box::new(MtpDecoder::new(&self.model, room + o.max_drafts + 2, o)?),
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
        let mut s = self.begin(req, on_event)?;
        let mut a = self.read_prompt(s, req, true, cancel, &AtomicBool::new(false))?;
        while a.s.wants_more() {
            if cancel.load(Ordering::Relaxed) {
                a.s.finish = FinishReason::Cancelled;
                break;
            }
            let id = self.next_token(&mut a)?;
            if !self.accept(&mut a.s, id, on_event) {
                break;
            }
            match &mut a.run {
                Run::Plain(st) => plain_next(&self.model, st, &[id], &a.s.sampler, &mut a.logits, &mut a.pick)?,
                Run::Switching => return Err(Error::backend("internal: a request's state was being switched")),
                Run::Mtp(d) => {
                    if a.logits.take().is_some() {
                        d.start(id)?; // the first token came from the prompt's logits
                    }
                }
            }
        }
        s = a.s;
        Ok(self.end(s, on_event))
    }

    /// Start a request: check it and send `Started`.
    fn begin(&self, req: &GenRequest, on_event: &mut dyn FnMut(Event)) -> Result<Session> {
        let (ids, effort) = self.check(req)?;
        let params = req.sampling.clone().unwrap_or_else(|| SamplingParams::for_thinking(effort.thinking()));
        on_event(Event::Started { prompt_tokens: ids.len(), effort });
        let drafter = self.drafter_for(req, &params);
        let pick = self.pick_drafts(&params);
        Ok(Session {
            drafter,
            pick,
            mtp: self.drafts_for_kind(drafter, &params),
            drafted: 0,
            accepted: 0,
            draft_steps: 0,
            spec: None,
            sampler: Sampler::new(params),
            reasoning: effort.thinking(),
            ids,
            effort,
            in_tools: false,
            out: Vec::new(),
            dec: StreamDecoder::default(),
            held: String::new(),
            finish: FinishReason::Length,
            done: false,
            max_tokens: req.max_tokens,
            stop: req.stop.clone(),
            t0: Instant::now(),
            ttft: 0.0,
            t1: Instant::now(),
        })
    }

    /// Read the prompt, in chunks, stopping early if the request is
    /// cancelled. With `mtp`, for a request where drafting can't change the
    /// output (see spec.rs; SQUATCHSERVE_MTP=0 turns it off), the MTP head
    /// reads along so the request can draft.
    /// `closing` (the scheduler unloading the model) stops it as `cancel` does.
    fn read_prompt(&self, s: Session, req: &GenRequest, mtp: bool, cancel: &AtomicBool, closing: &AtomicBool) -> Result<Active<'_>> {
        // room for the prompt and a first stretch of output; the caches grow if needed
        let cap = s.ids.len() + req.max_tokens.min(4096);
        let opts = match s.mtp.clone() {
            Some(o) if mtp => Some(o),
            _ => None,
        };
        let mut run = match &opts {
            Some(o) => {
                let mut d: Box<dyn Drafting + '_> = match (s.pick, &self.dflash) {
                    (Some((k_mtp, k_dfl)), Some(dr)) => {
                        Box::new(crate::pick::PickDecoder::new(&self.model, dr, cap + k_mtp.max(k_dfl) + 2, k_mtp, k_dfl, false)?)
                    }
                    _ => self.new_drafter_kind(s.drafter, cap, o)?,
                };
                d.set_limit(s.ids.len() + s.max_tokens + 8);
                Run::Mtp(d)
            }
            None => {
                let mut st = self.model.new_state(cap)?;
                st.set_limit(s.ids.len() + s.max_tokens + 8);
                Run::Plain(st)
            }
        };
        let mut logits = Vec::new();
        for chunk in s.ids.chunks(self.prefill_chunk.max(1)) {
            if cancel.load(Ordering::Relaxed) || closing.load(Ordering::SeqCst) {
                return Err(Error::cancelled("request cancelled while reading the prompt"));
            }
            logits = match &mut run {
                Run::Mtp(d) => d.read(chunk)?,
                Run::Plain(st) => self.model.forward(st, chunk, None)?,
                Run::Switching => return Err(Error::backend("internal: a request's state was being switched")),
            };
        }
        let mut a = Active { s, run, logits: Some(logits), pick: None, queue: std::collections::VecDeque::new(), input: None };
        a.s.decoding();
        Ok(a)
    }

    /// The next token of a request that has its logits or is drafting.
    fn next_token(&self, a: &mut Active) -> Result<u32> {
        if let Some(id) = a.pick.take() {
            return Ok(id);
        }
        if let Some(lg) = a.logits.as_mut() {
            return Ok(a.s.sampler.sample(lg));
        }
        if a.queue.is_empty() {
            match &mut a.run {
                Run::Mtp(d) => {
                    a.queue.extend(if d.sampled() { d.step_sampled(&mut a.s.sampler)? } else { d.step()? });
                    (a.s.drafted, a.s.accepted, a.s.draft_steps) = (d.stats().drafted, d.stats().accepted, d.stats().steps);
                    a.s.spec = Some(d.stats().clone());
                }
                Run::Plain(_) => return Err(Error::backend("a request has no logits to sample")),
                Run::Switching => return Err(Error::backend("internal: a request's state was being switched")),
            }
        }
        a.queue.pop_front().ok_or_else(|| Error::backend("a drafting step returned no tokens"))
    }

    /// Take one generated token: record it, stream its text. False once the
    /// request is finished (a stop token or string, or max_tokens).
    fn accept(&self, s: &mut Session, id: u32, on_event: &mut dyn FnMut(Event)) -> bool {
        let think_c = self.tokenizer.special_id(chat::THINK_C);
        let tool_o = self.tokenizer.special_id(chat::TOOL_CALL_O);
        s.sampler.observe(id);
        s.out.push(id);
        if self.stop_ids.contains(&id) {
            s.finish = FinishReason::Stop;
            s.done = true;
            return false;
        }
        if s.reasoning {
            if Some(id) == think_c {
                let rest = s.dec.finish();
                if !rest.is_empty() {
                    on_event(Event::Text { text: rest, reasoning: true });
                }
                s.reasoning = false;
            } else if !self.tokenizer.is_special(id) {
                let piece = s.dec.push(&self.tokenizer, id);
                if !piece.is_empty() {
                    on_event(Event::Text { text: piece, reasoning: true });
                }
            }
        } else if !s.in_tools {
            if Some(id) == tool_o {
                s.in_tools = true;
            } else {
                s.held.push_str(&s.dec.push(&self.tokenizer, id));
                if let Some(cut) = s.stop.iter().filter_map(|x| s.held.find(x.as_str())).min() {
                    s.held.truncate(cut);
                    if !s.held.is_empty() {
                        on_event(Event::Text { text: std::mem::take(&mut s.held), reasoning: false });
                    }
                    s.dec = StreamDecoder::default(); // drop bytes after the stop string
                    s.finish = FinishReason::Stop;
                    s.done = true;
                    return false;
                }
                // send all but a tail that could still begin a stop string
                let mut keep = 0;
                for x in &s.stop {
                    for k in (1..x.len().min(s.held.len() + 1)).rev() {
                        if s.held.is_char_boundary(s.held.len() - k) && x.starts_with(&s.held[s.held.len() - k..]) {
                            keep = keep.max(k);
                            break;
                        }
                    }
                }
                let send_to = s.held.len() - keep;
                if send_to > 0 {
                    let tail = s.held.split_off(send_to);
                    on_event(Event::Text { text: std::mem::replace(&mut s.held, tail), reasoning: false });
                }
            }
        }
        s.wants_more()
    }

    /// Finish a request: flush held text, parse the output.
    fn end(&self, mut s: Session, on_event: &mut dyn FnMut(Event)) -> GenResult {
        if !s.in_tools {
            s.held.push_str(&s.dec.finish());
            if !s.held.is_empty() {
                on_event(Event::Text { text: std::mem::take(&mut s.held), reasoning: s.reasoning });
            }
        }
        // Parse: a thinking prompt pre-fills "<think>", so put it back in front.
        let mut body = Vec::with_capacity(s.out.len() + 1);
        if s.effort.thinking() {
            if let Some(t) = self.tokenizer.special_id(chat::THINK_O) {
                body.push(t);
            }
        }
        body.extend_from_slice(&s.out);
        let mut parsed = chat::parse_response(&self.tokenizer, &body);
        if !s.stop.is_empty() {
            if let Some(content) = parsed.content.as_mut() {
                if let Some(cut) = s.stop.iter().filter_map(|x| content.find(x.as_str())).min() {
                    content.truncate(cut);
                }
            }
        }
        GenResult {
            prompt_tokens: s.ids.len(),
            output_ids: s.out,
            parsed,
            finish: s.finish,
            effort: s.effort,
            ttft: s.ttft,
            decode_seconds: s.t1.elapsed().as_secs_f64(),
            drafted: s.drafted,
            accepted: s.accepted,
            draft_steps: s.draft_steps,
            spec: s.spec,
        }
    }
}

/// One request's generation state (see `Engine::generate`).
struct Session {
    ids: Vec<u32>,
    effort: ReasoningEffort,
    /// This request's drafter (`Engine::drafter_for`; never `Auto`).
    drafter: DrafterKind,
    /// Picked while writing (`Engine::pick_drafts`): MTP and DFlash2
    /// drafts per step; it starts with MTP (faster on Halo for every short
    /// chat measured, code included: 2026-12-20).
    pick: Option<(usize, usize)>,
    /// Drafting for this request (see `Engine::drafts_for`), used while it
    /// runs alone.
    mtp: Option<MtpOptions>,
    /// MTP: tokens drafted and drafts kept so far, steps run.
    drafted: usize,
    accepted: usize,
    draft_steps: usize,
    /// MTP: the decoder's stats after its last step
    spec: Option<crate::spec::SpecStats>,
    sampler: Sampler,
    reasoning: bool,
    in_tools: bool,
    out: Vec<u32>,
    dec: StreamDecoder,
    /// content decoded but not yet sent (may be the start of a stop string)
    held: String,
    finish: FinishReason,
    done: bool,
    max_tokens: usize,
    stop: Vec<String>,
    t0: Instant,
    ttft: f64,
    t1: Instant,
}

impl Session {
    fn wants_more(&self) -> bool {
        !self.done && self.out.len() < self.max_tokens
    }
    /// The prompt is read: start the decode clock.
    fn decoding(&mut self) {
        self.ttft = self.t0.elapsed().as_secs_f64();
        self.t1 = Instant::now();
    }
}

/// How a request's tokens are made.
enum Run<'a> {
    Plain(crate::model::SeqState),
    Mtp(Box<dyn Drafting + 'a>),
    /// Only for a moment, while a drafting request hands over its state.
    Switching,
}

/// A request being generated: the next token comes from `logits` when
/// set, else (drafting) from `queue` or a new MTP step. `input` is a token
/// already sent but not yet run through the model (batched decoding).
struct Active<'a> {
    s: Session,
    run: Run<'a>,
    logits: Option<Vec<f32>>,
    /// Plain greedy decoding: the next token, picked on the device (see `plain_next`)
    pick: Option<u32>,
    queue: std::collections::VecDeque<u32>,
    input: Option<u32>,
}

/// One sequence decoded outside the scheduler (benchmarks, tests), the way
/// a request running alone is: plain decoding, or MTP drafting as
/// `Engine::drafts_for` chooses for the sampling settings.
pub struct Generator<'a> {
    run: Run<'a>,
    engine: &'a Engine,
    /// The prompt's logits, until the first token is taken.
    logits: Option<Vec<f32>>,
    /// Plain decoding: the last token, not yet run through the model.
    input: Option<u32>,
    /// Drafting: tokens decided but not yet returned.
    queue: std::collections::VecDeque<u32>,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_steps: usize,
}

impl<'a> Generator<'a> {
    /// Caches for `room` tokens (they grow if needed).
    pub fn new(engine: &'a Engine, room: usize, params: &SamplingParams) -> Result<Generator<'a>> {
        Self::with_drafting(engine, room, engine.drafts_for(params))
    }

    /// `new` with the drafting chosen by the caller (None: plain decoding;
    /// tests and benchmarks). Sampled drafting (`MtpOptions::sampled`) needs
    /// a request that isn't plain greedy; greedy drafting needs one that is.
    pub fn with_drafting(engine: &'a Engine, room: usize, mtp: Option<MtpOptions>) -> Result<Generator<'a>> {
        let run = match mtp {
            Some(o) => Run::Mtp(engine.new_drafter(room, &o)?),
            None => Run::Plain(engine.model.new_state(room)?),
        };
        Ok(Generator { run, engine, logits: None, input: None, queue: std::collections::VecDeque::new(), drafted: 0, accepted: 0, draft_steps: 0 })
    }

    /// Is the MTP head drafting?
    pub fn drafting(&self) -> bool {
        matches!(self.run, Run::Mtp(_))
    }

    /// Read the prompt (in chunks of `Engine::prefill_chunk`).
    pub fn prefill(&mut self, ids: &[u32], cancel: Option<&AtomicBool>) -> Result<()> {
        if ids.is_empty() {
            return Err(Error::invalid("empty prompt"));
        }
        for chunk in ids.chunks(self.engine.prefill_chunk.max(1)) {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Error::cancelled("request cancelled while reading the prompt"));
            }
            self.logits = Some(match &mut self.run {
                Run::Mtp(d) => d.read(chunk)?,
                Run::Plain(st) => self.engine.model.forward(st, chunk, None)?,
                Run::Switching => return Err(Error::backend("internal: a state was being switched")),
            });
        }
        Ok(())
    }

    /// The next token (observed by `sampler`).
    pub fn next(&mut self, sampler: &mut Sampler) -> Result<u32> {
        let id = if let Some(mut lg) = self.logits.take() {
            let id = sampler.sample(&mut lg);
            match &mut self.run {
                Run::Mtp(d) => d.start(id)?,
                _ => self.input = Some(id),
            }
            id
        } else {
            match &mut self.run {
                Run::Plain(st) => {
                    let x = self.input.ok_or_else(|| Error::invalid("Generator::next before prefill"))?;
                    let mut lg = self.engine.model.forward(st, &[x], None)?;
                    let id = sampler.sample(&mut lg);
                    self.input = Some(id);
                    id
                }
                Run::Mtp(d) => {
                    if self.queue.is_empty() {
                        self.queue.extend(if d.sampled() { d.step_sampled(sampler)? } else { d.step()? });
                        (self.drafted, self.accepted, self.draft_steps) = (d.stats().drafted, d.stats().accepted, d.stats().steps);
                    }
                    self.queue.pop_front().ok_or_else(|| Error::backend("a drafting step returned no tokens"))?
                }
                Run::Switching => return Err(Error::backend("internal: a state was being switched")),
            }
        };
        sampler.observe(id);
        Ok(id)
    }
}

// ---------------------------------------------------------------- scheduler

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Requests allowed to wait (not counting the ones running).
    pub max_queue: usize,
    /// Requests decoded together (1 = one at a time). At most 8: the GPU
    /// kernels give each row the same result as alone only up to 8 rows.
    pub max_batch: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        let max_batch = std::env::var("SQUATCHSERVE_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(1, 8);
        SchedulerConfig { max_queue: 32, max_batch }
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

/// Runs requests on its own thread: up to `max_batch` of them are decoded
/// together (one model step for all, each with its own caches); a request
/// running alone drafts with the MTP head where it can.
pub struct Scheduler {
    tx: Mutex<Option<SyncSender<Job>>>,
    waiting: Arc<AtomicUsize>,
    cfg: SchedulerConfig,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Set when shutting down: queued jobs are dropped, running ones stop.
    closing: Arc<AtomicBool>,
    engine: Arc<Engine>,
}

/// The wait when other requests share the engine: a client that stops
/// reading is cancelled after this, rather than stalling everyone.
const SHARED_SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Send an event, waiting at most SEND_TIMEOUT for room. False = give up.
fn send_bounded(tx: &SyncSender<Event>, e: Event) -> bool {
    send_within(tx, e, SEND_TIMEOUT)
}

/// Stream an event to a running request. Nothing is sent once it is
/// cancelled; a client that doesn't take it in time is cancelled.
fn send_or_cancel(tx: &SyncSender<Event>, cancel: &AtomicBool, e: Event, shared: bool) {
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    if !send_within(tx, e, if shared { SHARED_SEND_TIMEOUT } else { SEND_TIMEOUT }) {
        cancel.store(true, Ordering::Relaxed);
    }
}

fn send_within(tx: &SyncSender<Event>, mut e: Event, timeout: std::time::Duration) -> bool {
    let deadline = Instant::now() + timeout;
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
        let (w, cl) = (waiting.clone(), closing.clone());
        let engine_ref = engine.clone();
        // batched rows match decoding alone only on a batch-invariant backend
        let max_batch = if engine.model.backend.batch_invariant() { cfg.max_batch.clamp(1, 8) } else { 1 };
        let worker = std::thread::Builder::new()
            .name("squatchserve-engine".into())
            .spawn(move || worker_loop(&engine, &rx, &w, &cl, max_batch))
            .expect("spawn engine thread");
        Scheduler { tx: Mutex::new(Some(tx)), waiting, cfg, worker: Mutex::new(Some(worker)), closing, engine: engine_ref }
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

/// A running request in the worker.
struct Live<'a> {
    job: Job,
    a: Active<'a>,
    /// This request alone failed (e.g. its caches couldn't grow): it ends
    /// with this error while the others carry on.
    failed: Option<Error>,
}

impl Live<'_> {
    /// Send an event; a client that left or stopped reading cancels it.
    fn send(&self, e: Event) {
        send_or_cancel(&self.job.tx, &self.job.cancel, e, false);
    }
}

/// The engine thread: take requests, read their prompts, decode the running
/// ones together, finish them as they end.
fn worker_loop(engine: &Engine, rx: &Receiver<Job>, waiting: &AtomicUsize, closing: &AtomicBool, max_batch: usize) {
    let mut live: Vec<Live> = Vec::new();
    loop {
        // take new requests while there is room (wait for one when idle)
        while live.len() < max_batch {
            let job = if live.is_empty() {
                match rx.recv() {
                    Ok(j) => j,
                    Err(_) => return, // shut down, nothing running
                }
            } else {
                match rx.try_recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            waiting.fetch_sub(1, Ordering::SeqCst);
            if closing.load(Ordering::SeqCst) {
                let _ = job.tx.try_send(Event::Error(Error::cancelled("the model was unloaded")));
                continue;
            }
            if job.cancel.load(Ordering::Relaxed) {
                continue;
            }
            // drafting only for a request that starts alone (or that can
            // never share a batch: then others just wait their turn)
            let alone = live.is_empty() && (max_batch == 1 || waiting.load(Ordering::SeqCst) == 0);
            let tx = job.tx.clone();
            let cancel = job.cancel.clone();
            let shared = !live.is_empty();
            let mut send = |e: Event| send_or_cancel(&tx, &cancel, e, shared);
            let started = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Active> {
                let s = engine.begin(&job.req, &mut send)?;
                engine.read_prompt(s, &job.req, alone, &job.cancel, closing)
            }));
            match started {
                Ok(Ok(a)) => live.push(Live { job, a, failed: None }),
                Ok(Err(e)) => {
                    let _ = send_bounded(&job.tx, Event::Error(e));
                }
                Err(_) => {
                    let _ = send_bounded(&job.tx, Event::Error(Error::backend("the engine failed while reading the prompt (internal error)")));
                }
            }
        }
        if live.is_empty() {
            continue;
        }
        if closing.load(Ordering::SeqCst) {
            for l in &live {
                l.job.cancel.store(true, Ordering::SeqCst);
            }
        }
        let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_round(engine, &mut live, waiting, max_batch)));
        let shared = live.len() > 1;
        match step {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                for l in live.drain(..) {
                    l.send(Event::Error(e.clone()));
                }
            }
            Err(_) => {
                for l in live.drain(..) {
                    l.send(Event::Error(Error::backend("the engine failed while generating (internal error)")));
                }
            }
        }
        // finished requests leave
        let mut i = 0;
        while i < live.len() {
            if !live[i].a.s.wants_more() {
                let l = live.swap_remove(i);
                if let Some(e) = l.failed {
                    let _ = send_within(&l.job.tx, Event::Error(e), SHARED_SEND_TIMEOUT);
                    continue;
                }
                let r = {
                    let (tx, cancel) = (l.job.tx.clone(), l.job.cancel.clone());
                    engine.end(l.a.s, &mut |e| send_or_cancel(&tx, &cancel, e, shared))
                };
                let _ = send_within(&l.job.tx, Event::Done(r), if shared { SHARED_SEND_TIMEOUT } else { SEND_TIMEOUT });
            } else {
                i += 1;
            }
        }
    }
}

/// One round of decoding. A request alone (nothing waiting) that drafts
/// takes one MTP step. Otherwise drafting requests switch to plain decoding
/// and every request gets one token, the model running for all of them at
/// once (on a batch-invariant backend each gets exactly what it would
/// alone). With `max_batch` 1 (backends that aren't batch-invariant) a
/// waiting request can't join anyway, so the running one keeps drafting.
/// One plain decoding step of one sequence. Greedy without penalties (what
/// `Sampler::sample` then does is take the largest logit, lowest id on ties):
/// the token is picked on the device into `pick` (SQUATCHSERVE_DEVICE_ARGMAX=1,
/// off by default); otherwise the logits are read back into `logits`.
fn plain_next(model: &Model, st: &mut SeqState, ids: &[u32], sampler: &Sampler, logits: &mut Option<Vec<f32>>, pick: &mut Option<u32>) -> Result<()> {
    if device_argmax() && sampler.params.temperature == 0.0 && !sampler.penalized() {
        *logits = None;
        *pick = Some(model.forward_argmax(st, ids)?);
    } else {
        *pick = None;
        *logits = Some(model.forward(st, ids, None)?);
    }
    Ok(())
}

/// SQUATCHSERVE_DEVICE_ARGMAX=1: greedy plain decoding picks its tokens on the device.
fn device_argmax() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SQUATCHSERVE_DEVICE_ARGMAX").is_ok_and(|v| v.trim() == "1"))
}

fn decode_round(engine: &Engine, live: &mut [Live], waiting: &AtomicUsize, max_batch: usize) -> Result<()> {
    for l in live.iter_mut() {
        if l.job.cancel.load(Ordering::Relaxed) && l.a.s.wants_more() {
            l.a.s.finish = FinishReason::Cancelled;
            l.a.s.done = true;
        }
    }
    let solo = live.len() == 1 && (max_batch == 1 || waiting.load(Ordering::SeqCst) == 0);
    let shared = live.len() > 1;
    if solo && matches!(live[0].a.run, Run::Mtp(_)) {
        let l = &mut live[0];
        if !l.a.s.wants_more() {
            return Ok(());
        }
        // the first token, or every token of one draft-and-verify step
        loop {
            let id = engine.next_token(&mut l.a)?;
            let (tx, cancel) = (l.job.tx.clone(), l.job.cancel.clone());
            let more = engine.accept(&mut l.a.s, id, &mut |e| send_or_cancel(&tx, &cancel, e, false));
            if let Run::Mtp(d) = &mut l.a.run {
                if more && l.a.logits.take().is_some() {
                    d.start(id)?;
                    // not run through the main model yet (the next step
                    // does it): if others arrive first, it is the input of
                    // the batched step
                    l.a.input = Some(id);
                    return Ok(());
                }
            }
            l.a.input = Some(id);
            if !more || l.a.queue.is_empty() {
                return Ok(());
            }
        }
    }
    // switch drafting requests to plain decoding (between steps, so their
    // queues are empty: `input` is the last token sent, not yet run)
    for l in live.iter_mut() {
        if matches!(l.a.run, Run::Mtp(_)) && l.a.queue.is_empty() {
            let run = std::mem::replace(&mut l.a.run, Run::Switching);
            if let Run::Mtp(d) = run {
                let mut st = d.into_state();
                st.set_limit(l.a.s.ids.len() + l.a.s.max_tokens + 8);
                // the decoder's stats cover only part of this request now
                l.a.s.spec = None;
                l.a.run = Run::Plain(st);
            }
            if l.a.logits.is_none() && l.a.input.is_none() {
                return Err(Error::backend("a drafting request has neither logits nor a next input"));
            }
        }
    }
    // each request's next input: a token sampled now, or one already sent
    let mut idx = Vec::new();
    let mut ids = Vec::new();
    for (i, l) in live.iter_mut().enumerate() {
        if !l.a.s.wants_more() {
            continue;
        }
        let id = match l.a.input.take() {
            Some(id) => id,
            None => {
                let id = engine.next_token(&mut l.a)?;
                let (tx, cancel) = (l.job.tx.clone(), l.job.cancel.clone());
                let more = engine.accept(&mut l.a.s, id, &mut |e| send_or_cancel(&tx, &cancel, e, shared));
                if !more {
                    continue;
                }
                id
            }
        };
        l.a.logits = None;
        l.a.pick = None;
        // grow this request's caches now: if that fails, only it ends
        if let Run::Plain(st) = &mut l.a.run {
            let need = st.pos() + 1;
            if let Err(e) = engine.model.reserve(st, need) {
                l.a.s.done = true;
                l.failed = Some(e);
                continue;
            }
        }
        idx.push(i);
        ids.push(id);
    }
    if ids.is_empty() {
        return Ok(());
    }
    if ids.len() == 1 {
        let l = &mut live[idx[0]];
        if let Run::Plain(st) = &mut l.a.run {
            plain_next(&engine.model, st, &ids, &l.a.s.sampler, &mut l.a.logits, &mut l.a.pick)?;
        }
        return Ok(());
    }
    let mut states: Vec<&mut crate::model::SeqState> = Vec::with_capacity(ids.len());
    let mut k = 0;
    for (i, l) in live.iter_mut().enumerate() {
        if k < idx.len() && idx[k] == i {
            match &mut l.a.run {
                Run::Plain(st) => states.push(st),
                Run::Mtp(_) => return Err(Error::backend("a drafting request in a batch")),
                Run::Switching => return Err(Error::backend("internal: a request's state was being switched")),
            }
            k += 1;
        }
    }
    let lgs = engine.model.forward_batch(&mut states, &ids)?;
    for (i, lg) in idx.into_iter().zip(lgs) {
        live[i].a.logits = Some(lg);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_block_default_is_a_block_size() {
        // unset: the default block size, as drafts (block - 1), like a setting
        let unset = "SQUATCHSERVE_TEST_DFLASH2_BLOCK_NEVER_SET";
        assert_eq!(dflash_block_env(unset, 8).unwrap(), 7);
        assert_eq!(dflash_block_env(unset, 4).unwrap(), 3);
        assert_eq!(dflash_block_env(unset, 0).unwrap(), 0);
        assert_eq!(dflash2_default_block("metal"), 8);
        assert_eq!(dflash2_default_block("cuda"), DFLASH2_DEFAULT_BLOCK);
    }

    #[test]
    fn default_drafter_per_backend() {
        use DrafterKind::*;
        for (be, gguf, folder, want) in [
            ("cuda", false, true, DFlash2),
            ("metal", false, true, Auto),
            ("vulkan", true, true, Auto),
            ("rocm", true, true, Auto),
            ("vulkan", false, true, DFlash2),
            ("rocm", false, true, Mtp),
            ("cpu", false, true, Mtp),
            ("cpu", true, true, Mtp),
            ("cuda", false, false, Mtp),
            ("metal", false, false, Mtp),
            ("vulkan", true, false, Mtp),
            ("rocm", true, false, Mtp),
        ] {
            assert_eq!(default_drafter(be, gguf, folder), want, "{be} gguf={gguf} folder={folder}");
        }
    }

    fn user(msgs: &[(&str, &str)]) -> GenRequest {
        GenRequest {
            messages: msgs.iter().map(|(r, c)| Value::obj([("role", Value::str(*r)), ("content", Value::str(*c))])).collect(),
            tools: None,
            chat: ChatOptions::default(),
            sampling: None,
            max_tokens: 1,
            stop: vec![],
        }
    }

    #[test]
    fn code_requests_are_told_from_chat() {
        for code in [
            "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
            "Why does this crash?\n```\nlet x = v[3];\n```",
            "How do I reverse a list in Rust?",
            "fix the bug in my script",
            "What's a good regex for emails?",
            "Explain this C++ template error",
            "I'm learning programming; which scripts should I write first?",
            "My bugs keep coming back after each release",
            "Is python3 still worth learning?",
        ] {
            assert!(looks_like_code(&user(&[("user", code)])), "{code:?} should look like code");
        }
        for chat in [
            "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
            "Write a long, detailed essay about the history of lighthouses. Use at least 800 words.",
            "What should I cook tonight? I have rice, eggs and spinach.",
            "The rusty gate squeaks; any tips?",
            "I'm trusting you with this: summarise the meeting notes.",
            "Please select the best option for a weekend trip.",
            "What's on the festival programme this year?",
        ] {
            assert!(!looks_like_code(&user(&[("user", chat)])), "{chat:?} should look like chat");
        }
        // only the last user message counts
        assert!(!looks_like_code(&user(&[("user", "write some python"), ("assistant", "ok"), ("user", "thanks! now a poem about autumn")])));
        // content given as parts
        let parts = GenRequest {
            messages: vec![Value::obj([
                ("role", Value::str("user")),
                ("content", Value::Array(vec![Value::obj([("type", Value::str("text")), ("text", Value::str("refactor this method"))])])),
            ])],
            ..user(&[])
        };
        assert!(looks_like_code(&parts));
        assert!(!looks_like_code(&user(&[])));
    }

    #[test]
    fn auto_parses() {
        assert_eq!(DrafterKind::parse("auto"), Ok(DrafterKind::Auto));
        assert_eq!(DrafterKind::parse(" DFlash2 "), Ok(DrafterKind::DFlash2));
        assert!(DrafterKind::parse("nope").is_err());
    }
}
