//! SquatchServe's OpenAI-compatible HTTP server (Rust).
//!
//! Security behaviour is ported from the Python server's security-fixes
//! branch: listens on 127.0.0.1 by default, checks the Host header,
//! keeps every model operation inside the models folder, downloads only
//! from approved orgs, and keeps fingerprinted pull records.

pub mod api;
pub mod backends;
pub mod hosts;
pub mod http;
pub mod hub;
pub mod log;
pub mod safety;

use api::{LoadedModel, Loader};
use squatchserve_core::engine::{Engine, GenRequest, Scheduler, SchedulerConfig, Submission};
use squatchserve_core::json::Value;
use squatchserve_core::model::LoadOptions;
use squatchserve_core::ple::PlePrefetch;
use std::path::Path;
use std::sync::Arc;

/// The real loader: builds an Engine on the chosen backend and runs it on a
/// scheduler thread.
pub struct EngineLoader {
    pub backend_setting: String,
    pub load_mtp: bool,
    pub ple_prefetch: PlePrefetch,
    /// MTP drafts per step for greedy requests (Some(0) = off); None: the
    /// backend's default (`squatchserve_core::spec::default_drafts`).
    pub mtp_drafts: Option<usize>,
    /// Adapt the greedy drafts per step up to `mtp_drafts`.
    pub mtp_adaptive: bool,
    /// Drafts per step for sampled requests (speculative sampling; Some(0) =
    /// off); None: the backend's default.
    pub mtp_sampled_drafts: Option<usize>,
    /// Adapt the sampled drafts per step up to `mtp_sampled_drafts`.
    pub mtp_sampled_adaptive: bool,
    /// MTP head from another checkpoint of the same model (MLX files have none).
    pub mtp_dir: Option<std::path::PathBuf>,
    pub weights: squatchserve_core::model::WeightFormat,
    pub max_context: usize,
    pub max_queue: usize,
    /// Where to warn that drafting is off for a model without an MTP head.
    pub log: Option<Arc<log::Log>>,
}

pub struct LoadedEngine {
    engine: Arc<Engine>,
    scheduler: Scheduler,
}

impl LoadedModel for LoadedEngine {
    fn submit(&self, req: GenRequest) -> squatchserve_core::Result<Submission> {
        self.scheduler.submit(req)
    }
    fn shutdown(&self) {
        self.scheduler.shutdown();
    }
    fn describe(&self) -> Value {
        let info = self.engine.model.backend.info();
        Value::obj([
            ("backend", Value::str(info.name)),
            ("device", Value::str(info.device)),
            ("max_context", Value::int(self.engine.max_context as i64)),
            ("mtp_drafts", Value::int(self.engine.mtp_drafts as i64)),
            ("mtp_drafts_sampled", Value::int(self.engine.mtp_drafts_sampled as i64)),
            ("mtp_adaptive", Value::Bool(self.engine.mtp_adaptive)),
            ("mtp_adaptive_sampled", Value::Bool(self.engine.mtp_adaptive_sampled)),
            ("weights", Value::str(self.engine.model.weights.name())),
            ("waiting", Value::int(self.scheduler.waiting() as i64)),
            ("load_seconds", Value::float((self.engine.model.load_seconds * 10.0).round() / 10.0)),
            ("weight_cache", Value::str(self.engine.model.weight_cache.clone())),
        ])
    }
}

impl Loader for EngineLoader {
    fn load(&self, _name: &str, path: &Path, _verified: bool) -> Result<Arc<dyn LoadedModel>, String> {
        let backend = backends::create(&self.backend_setting)?;
        // the head is only taken from another checkpoint when drafting isn't off
        let drafting_off = self.mtp_drafts == Some(0) && self.mtp_sampled_drafts == Some(0);
        let opts = LoadOptions {
            load_mtp: self.load_mtp,
            ple_prefetch: self.ple_prefetch,
            weights: self.weights,
            mtp_dir: if drafting_off { None } else { self.mtp_dir.clone() },
        };
        let mut engine = Engine::load(path, backend, &opts).map_err(|e| e.message)?;
        engine.max_context = self.max_context;
        if let Some(n) = self.mtp_drafts {
            engine.mtp_drafts = n;
            engine.mtp_adaptive = self.mtp_adaptive;
        }
        if let Some(n) = self.mtp_sampled_drafts {
            engine.mtp_drafts_sampled = n;
            engine.mtp_adaptive_sampled = self.mtp_sampled_adaptive;
        }
        if engine.model.mtp.is_none() {
            if (self.mtp_drafts.is_some_and(|n| n > 0) || self.mtp_sampled_drafts.is_some_and(|n| n > 0))
                && let Some(log) = &self.log
            {
                log.warn(&format!("{}: no MTP head (MLX files have none: --mtp-dir <FP8 checkpoint>), so drafting is off for this model", path.display()));
            }
            engine.mtp_drafts = 0;
            engine.mtp_drafts_sampled = 0;
        }
        let engine = Arc::new(engine);
        let scheduler = Scheduler::start(engine.clone(), SchedulerConfig { max_queue: self.max_queue, ..SchedulerConfig::default() });
        Ok(Arc::new(LoadedEngine { engine, scheduler }))
    }
}
