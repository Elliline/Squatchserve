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
use std::path::Path;
use std::sync::Arc;

/// The real loader: builds an Engine on the chosen backend and runs it on a
/// scheduler thread.
pub struct EngineLoader {
    pub backend_setting: String,
    pub load_mtp: bool,
    /// Drafts per step for greedy requests (0: off; needs the MTP head).
    pub mtp_drafts: usize,
    /// Drafts per step for sampled requests (0: off; speculative sampling).
    pub mtp_sampled_drafts: usize,
    /// MTP head from another checkpoint of the same model (MLX files have none).
    pub mtp_dir: Option<std::path::PathBuf>,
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
            ("waiting", Value::int(self.scheduler.waiting() as i64)),
            ("load_seconds", Value::float((self.engine.model.load_seconds * 10.0).round() / 10.0)),
        ])
    }
}

impl Loader for EngineLoader {
    fn load(&self, _name: &str, path: &Path, _verified: bool) -> Result<Arc<dyn LoadedModel>, String> {
        let backend = backends::create(&self.backend_setting)?;
        // the head is only taken from another checkpoint when drafting is on
        let opts = LoadOptions { load_mtp: self.load_mtp, mtp_dir: if self.mtp_drafts > 0 || self.mtp_sampled_drafts > 0 { self.mtp_dir.clone() } else { None } };
        let mut engine = Engine::load(path, backend, &opts).map_err(|e| e.message)?;
        engine.max_context = self.max_context;
        engine.mtp_drafts = if engine.model.mtp.is_some() { self.mtp_drafts } else { 0 };
        engine.mtp_drafts_sampled = if engine.model.mtp.is_some() { self.mtp_sampled_drafts } else { 0 };
        if (self.mtp_drafts > 0 || self.mtp_sampled_drafts > 0) && engine.model.mtp.is_none() {
            if let Some(log) = &self.log {
                log.warn(&format!("{}: no MTP head (MLX files have none: --mtp-dir <FP8 checkpoint>), so --mtp-drafts is off for this model", path.display()));
            }
        }
        let engine = Arc::new(engine);
        let scheduler = Scheduler::start(engine.clone(), SchedulerConfig { max_queue: self.max_queue });
        Ok(Arc::new(LoadedEngine { engine, scheduler }))
    }
}
