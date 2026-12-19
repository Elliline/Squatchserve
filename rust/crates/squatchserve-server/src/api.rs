//! Request handling, independent of the HTTP library (so tests can call it
//! directly).
//!
//! Endpoints:
//!   GET    /                       name and version
//!   GET    /v1/models              OpenAI-style model list
//!   POST   /v1/chat/completions    OpenAI-style chat (stream or not)
//!   GET    /api/tags               models in the models folder
//!   GET    /api/ps                 loaded models
//!   POST   /api/load   {name}      load a model
//!   POST   /api/unload {name}      unload it (frees its memory)
//!   POST   /api/pull   {name}      download "org/repo" (approved orgs only)
//!   DELETE /api/delete {name}      delete a model folder
//!
//! Every request first passes the Host check (hosts.rs). Every model name
//! passes the models-folder checks (safety.rs) before anything is touched.

use crate::hosts::HostPolicy;
use crate::hub::Hub;
use crate::log::{iso_now, Log};
use crate::safety::{self, Paths, Refusal};
use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
use squatchserve_core::engine::{Event, FinishReason, GenRequest, GenResult, Submission};
use squatchserve_core::json::{self, Value};
use squatchserve_core::sampling::SamplingParams;
use squatchserve_core::ErrorKind;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header_values(&self, name: &str) -> Vec<String> {
        self.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone()).collect()
    }
}

pub enum Body {
    Full(Vec<u8>),
    /// Pieces sent as they arrive (chunked); the stream ends when the sender is dropped.
    Stream(Receiver<Vec<u8>>),
}

pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Body,
}

impl Response {
    pub fn json(status: u16, v: &Value) -> Response {
        Response { status, content_type: "application/json", body: Body::Full(json::to_string(v).into_bytes()) }
    }
    /// FastAPI-style error: {"detail": "..."} (what the Python server returns).
    pub fn detail(status: u16, msg: &str) -> Response {
        Response::json(status, &Value::obj([("detail", Value::str(msg))]))
    }
    /// OpenAI-style error.
    pub fn openai_error(status: u16, msg: &str, kind: &str) -> Response {
        Response::json(
            status,
            &Value::obj([("error", Value::obj([("message", Value::str(msg)), ("type", Value::str(kind)), ("code", Value::int(status as i64))]))]),
        )
    }
    /// Read the whole body (tests).
    pub fn body_text(self) -> String {
        match self.body {
            Body::Full(b) => String::from_utf8_lossy(&b).into_owned(),
            Body::Stream(rx) => rx.into_iter().map(|b| String::from_utf8_lossy(&b).into_owned()).collect(),
        }
    }
}

/// A loaded model the server can send requests to.
pub trait LoadedModel: Send + Sync {
    fn submit(&self, req: GenRequest) -> squatchserve_core::Result<Submission>;
    /// Called when the model is unloaded (stop its worker, free memory).
    fn shutdown(&self) {}
    fn describe(&self) -> Value {
        Value::Null
    }
}

/// Loads models. The real one builds an Engine on the chosen backend; tests
/// use a fake that records calls.
pub trait Loader: Send + Sync {
    fn load(&self, name: &str, path: &Path, verified: bool) -> Result<Arc<dyn LoadedModel>, String>;
}

struct Loaded {
    model: Arc<dyn LoadedModel>,
    path: PathBuf,
    verified: bool,
    org: Option<String>,
    loaded_at: SystemTime,
}

#[derive(Clone, Debug)]
pub struct Limits {
    /// Biggest request body accepted.
    pub max_body: usize,
    /// max_tokens when the request doesn't say.
    pub default_max_tokens: usize,
    /// Most models loaded at once (loading another unloads the oldest).
    pub max_loaded: usize,
    /// Largest max_tokens a request may ask for.
    pub max_tokens_cap: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_body: 8 << 20, default_max_tokens: 8192, max_loaded: 1, max_tokens_cap: 262_144 }
    }
}

pub struct App {
    pub paths: Paths,
    pub log: Arc<Log>,
    pub hosts: HostPolicy,
    pub hub: Arc<dyn Hub>,
    pub loader: Arc<dyn Loader>,
    pub limits: Limits,
    loaded: Mutex<BTreeMap<String, Loaded>>,
    /// Folders with a pull running now.
    pulls: Arc<Mutex<BTreeSet<String>>>,
    /// Pull threads (tests wait on these).
    pull_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    load_lock: Mutex<()>,
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn body_json(req: &Request) -> Result<Value, Response> {
    let text = std::str::from_utf8(&req.body).map_err(|_| Response::detail(422, "the request body is not UTF-8"))?;
    json::parse(text).map_err(|e| Response::detail(422, &format!("the request body is not valid JSON: {e}")))
}

fn str_field(v: &Value, key: &str) -> Result<String, Response> {
    match v.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        _ => Err(Response::detail(422, &format!("field {key:?} (a string) is required"))),
    }
}

impl App {
    pub fn new(paths: Paths, log: Arc<Log>, hub: Arc<dyn Hub>, loader: Arc<dyn Loader>, limits: Limits) -> App {
        App {
            paths,
            log,
            hosts: HostPolicy::new(),
            hub,
            loader,
            limits,
            loaded: Mutex::new(BTreeMap::new()),
            pulls: Arc::new(Mutex::new(BTreeSet::new())),
            pull_threads: Mutex::new(Vec::new()),
            load_lock: Mutex::new(()),
        }
    }

    pub fn handle(&self, req: Request) -> Response {
        if let Err((body, line)) = self.hosts.check(&req.header_values("host")) {
            self.log.warn(&format!("{line} (path={:?})", req.path));
            return Response::json(403, &Value::obj([("error", Value::str(body))]));
        }
        if let Err(msg) = self.check_cross_site(&req) {
            self.log.warn(&format!("REFUSED request: {msg} (path={:?})", req.path));
            return Response::json(403, &Value::obj([("error", Value::str(msg))]));
        }
        if req.body.len() > self.limits.max_body {
            return Response::detail(413, &format!("request body too large (limit {} bytes)", self.limits.max_body));
        }
        let m = req.method.as_str();
        match (m, req.path.as_str()) {
            ("GET", "/") => Response::json(200, &Value::obj([("name", Value::str("SquatchServe")), ("version", Value::str(VERSION)), ("engine", Value::str("rust"))])),
            ("GET", "/api/tags") => self.tags(),
            ("GET", "/api/ps") => self.ps(),
            ("GET", "/v1/models") => self.v1_models(),
            ("POST", "/api/load") => self.api_load(&req),
            ("POST", "/api/unload") => self.api_unload(&req),
            ("POST", "/api/pull") => self.api_pull(&req),
            ("DELETE", "/api/delete") => self.api_delete(&req),
            ("POST", "/v1/chat/completions") => self.chat_completions(&req),
            (_, "/" | "/api/tags" | "/api/ps" | "/v1/models" | "/api/load" | "/api/unload" | "/api/pull" | "/api/delete" | "/v1/chat/completions") => {
                Response::detail(405, "Method Not Allowed")
            }
            _ => Response::detail(404, "Not Found"),
        }
    }

    /// Web pages can't use this API: the Host check stops DNS rebinding, and
    /// this stops a page on another site from sending requests the browser
    /// doesn't check first (a "simple" POST with a text/plain body).
    /// Requests that change anything must be JSON (browsers ask the server
    /// before sending JSON cross-site, and we never say yes), and a request
    /// a browser marks as coming from another site, or from a web page that
    /// isn't on a local name, is refused.
    fn check_cross_site(&self, req: &Request) -> Result<(), String> {
        if req.header_values("sec-fetch-site").iter().any(|v| v.trim().eq_ignore_ascii_case("cross-site")) {
            return Err("this request came from another web site".into());
        }
        for origin in req.header_values("origin") {
            let o = origin.trim();
            let host = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://"));
            let ok = match host {
                Some(h) => crate::hosts::host_header_name(h).is_some_and(|n| self.hosts.allowed().contains(&n)),
                None => false,
            };
            if !ok {
                return Err(format!("this request came from the web page {o:?}"));
            }
        }
        if req.method == "POST" || req.method == "DELETE" {
            let ct = req.header_values("content-type");
            let json = ct.len() == 1 && ct[0].split(';').next().is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"));
            if !json {
                return Err("requests that change something must have Content-Type: application/json".into());
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ lists

    fn tags(&self) -> Response {
        let models: Vec<Value> = self
            .paths
            .available_models()
            .into_iter()
            .map(|(name, _, kind, size, mtime)| {
                let modified = mtime.duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
                Value::obj([
                    ("name", Value::str(name.clone())),
                    ("model", Value::str(name)),
                    ("modified_at", Value::int(modified)),
                    ("size", Value::int(size as i64)),
                    ("details", Value::obj([("format", Value::str(kind))])),
                ])
            })
            .collect();
        Response::json(200, &Value::obj([("models", Value::Array(models))]))
    }

    fn ps(&self) -> Response {
        let loaded = self.loaded.lock().unwrap_or_else(|p| p.into_inner());
        let models: Vec<Value> = loaded
            .iter()
            .map(|(name, l)| {
                Value::obj([
                    ("name", Value::str(name.clone())),
                    ("model", Value::str(name.clone())),
                    ("path", Value::str(l.path.to_string_lossy())),
                    ("verified", Value::Bool(l.verified)),
                    ("org", l.org.clone().map(Value::str).unwrap_or(Value::Null)),
                    ("loaded_at", Value::int(l.loaded_at.duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0))),
                    ("details", l.model.describe()),
                ])
            })
            .collect();
        Response::json(200, &Value::obj([("models", Value::Array(models))]))
    }

    fn v1_models(&self) -> Response {
        let data: Vec<Value> = self
            .paths
            .available_models()
            .into_iter()
            .filter(|m| m.2 != "gguf")
            .map(|(name, ..)| Value::obj([("id", Value::str(name)), ("object", Value::str("model")), ("owned_by", Value::str("local"))]))
            .collect();
        Response::json(200, &Value::obj([("object", Value::str("list")), ("data", Value::Array(data))]))
    }

    // ------------------------------------------------------------ load / unload

    pub fn is_loaded(&self, name: &str) -> bool {
        self.loaded.lock().unwrap_or_else(|p| p.into_inner()).contains_key(name)
    }

    /// Find, check and load a model; returns it (already loaded is fine).
    fn ensure_loaded(&self, name: &str, action: &str) -> Result<Arc<dyn LoadedModel>, Response> {
        if let Some(l) = self.loaded.lock().unwrap_or_else(|p| p.into_inner()).get(name) {
            return Ok(l.model.clone());
        }
        let _guard = self.load_lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(l) = self.loaded.lock().unwrap_or_else(|p| p.into_inner()).get(name) {
            return Ok(l.model.clone());
        }
        let (path, is_gguf) = self.paths.locate_model(&self.log, name, action).map_err(|r| Response::detail(r.status(), r.message()))?;
        if is_gguf {
            return Err(Response::detail(400, &format!("{name} is a GGUF file; the Rust engine runs safetensors checkpoints only (use the Python server for GGUF)")));
        }
        let real = safety::resolve(&path);
        let (verified, org) = self.paths.decide_verified(&self.log, name, &real, is_gguf);
        if verified {
            self.log.info(&format!("VERIFIED MODEL LOAD: model={name:?} org={:?} time={}", org.as_deref().unwrap_or(""), iso_now()));
        }
        // Make room: unload the oldest models beyond the limit.
        let evicted: Vec<(String, Loaded)> = {
            let mut loaded = self.loaded.lock().unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::new();
            while loaded.len() >= self.limits.max_loaded.max(1) {
                let oldest = loaded.iter().min_by_key(|(_, l)| l.loaded_at).map(|(k, _)| k.clone());
                let Some(k) = oldest else { break };
                if let Some(l) = loaded.remove(&k) {
                    out.push((k, l));
                }
            }
            out
        };
        // shut down outside the lock: other requests keep working meanwhile
        for (k, l) in evicted {
            self.log.info(&format!("Unloading {k:?} to make room for {name:?}"));
            l.model.shutdown();
        }
        self.log.info(&format!("Loading {name:?}"));
        let t = Instant::now();
        let model = self.loader.load(name, &real, verified).map_err(|e| {
            self.log.error(&format!("Failed to load {name:?}: {e}"));
            Response::detail(500, &format!("Failed to load model: {e}"))
        })?;
        self.log.info(&format!("Loaded {name:?} in {:.1} s", t.elapsed().as_secs_f64()));
        self.loaded.lock().unwrap_or_else(|p| p.into_inner()).insert(
            name.to_string(),
            Loaded { model: model.clone(), path: real, verified, org, loaded_at: SystemTime::now() },
        );
        Ok(model)
    }

    fn api_load(&self, req: &Request) -> Response {
        let body = match body_json(req) {
            Ok(b) => b,
            Err(r) => return r,
        };
        let name = match str_field(&body, "name") {
            Ok(n) => n,
            Err(r) => return r,
        };
        if self.is_loaded(&name) {
            return Response::json(200, &Value::obj([("status", Value::str("already_loaded")), ("model", Value::str(name))]));
        }
        match self.ensure_loaded(&name, "load") {
            Ok(_) => Response::json(200, &Value::obj([("status", Value::str("loaded")), ("model", Value::str(name))])),
            Err(r) => r,
        }
    }

    fn unload(&self, name: &str) -> bool {
        let l = self.loaded.lock().unwrap_or_else(|p| p.into_inner()).remove(name);
        match l {
            Some(l) => {
                l.model.shutdown();
                self.log.info(&format!("Unloaded {name:?} - memory released"));
                true
            }
            None => false,
        }
    }

    fn api_unload(&self, req: &Request) -> Response {
        let body = match body_json(req) {
            Ok(b) => b,
            Err(r) => return r,
        };
        let name = match str_field(&body, "name") {
            Ok(n) => n,
            Err(r) => return r,
        };
        if self.unload(&name) {
            Response::json(200, &Value::obj([("status", Value::str("unloaded")), ("model", Value::str(name))]))
        } else {
            Response::detail(404, &format!("Model not loaded: {name}"))
        }
    }

    // ------------------------------------------------------------ pull

    fn api_pull(&self, req: &Request) -> Response {
        let body = match body_json(req) {
            Ok(b) => b,
            Err(r) => return r,
        };
        let model_id = match str_field(&body, "name") {
            Ok(n) => n,
            Err(r) => return r,
        };
        let (org, local) = match self.paths.check_pull_allowed(&self.log, &model_id) {
            Ok(x) => x,
            Err(r) => return Response::detail(r.status(), r.message()),
        };
        let folder = local.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let started_at = iso_now();
        let record = Value::obj([
            ("repo_id", Value::str(model_id.clone())),
            ("org", Value::str(org)),
            ("status", Value::str("downloading")),
            ("started_at", Value::str(started_at)),
        ]);
        {
            // check-and-claim under one lock, so two requests can't both pass
            let mut pulls = self.pulls.lock().unwrap_or_else(|p| p.into_inner());
            // a pull that finished since the first check may have changed the records
            if let Err(r) = self.paths.check_pull_allowed(&self.log, &model_id) {
                return Response::detail(r.status(), r.message());
            }
            if pulls.contains(&folder) {
                self.log.warn(&format!("REFUSED pull: {model_id:?} - a pull into {folder:?} is already running"));
                return Response::detail(409, &format!("A download into '{folder}' is already running; wait for it to finish."));
            }
            if let Err(r) = self.paths.save_pull_record(&folder, Some(record.clone())) {
                return Response::detail(r.status(), r.message());
            }
            pulls.insert(folder.clone());
        }
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(16);
        let line = |v: Value| (json::to_string(&v) + "\n").into_bytes();
        let _ = tx.send(line(Value::obj([("status", Value::str(format!("pulling {model_id}")))])));
        let _ = tx.send(line(Value::obj([("status", Value::str(format!("downloading to {}", local.display())))])));
        // The download runs on its own thread: if the client goes away it
        // still finishes, its record is still written, and the folder stays
        // claimed until then.
        let job = PullJob {
            paths: self.paths.clone(),
            log: self.log.clone(),
            hub: self.hub.clone(),
            pulls: self.pulls.clone(),
            model_id,
            folder,
            local,
            record,
        };
        let handle = std::thread::Builder::new()
            .name("squatchserve-pull".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run()))
                    .unwrap_or_else(|_| Err("the download failed (internal error)".to_string()));
                let msg = match result {
                    Ok(()) => Value::obj([("status", Value::str("success")), ("model", Value::str(job.folder.clone()))]),
                    Err(e) => Value::obj([("error", Value::str(e))]),
                };
                let _ = tx.send(line(msg)); // the client may be gone: fine
            })
            .expect("spawn pull thread");
        self.pull_threads.lock().unwrap_or_else(|p| p.into_inner()).push(handle);
        Response { status: 200, content_type: "application/x-ndjson", body: Body::Stream(rx) }
    }

    /// Wait for every pull thread (tests).
    pub fn join_pulls(&self) {
        let hs: Vec<_> = std::mem::take(&mut *self.pull_threads.lock().unwrap_or_else(|p| p.into_inner()));
        for h in hs {
            let _ = h.join();
        }
    }

    pub fn pulls_in_progress(&self) -> BTreeSet<String> {
        self.pulls.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    // ------------------------------------------------------------ delete

    fn refuse_if_pull_running(&self, name: &str) -> Result<(), Response> {
        let pulls = self.pulls.lock().unwrap_or_else(|p| p.into_inner());
        if pulls.contains(name) || pulls.contains(name.strip_suffix(".gguf").unwrap_or(name)) {
            self.log.warn(&format!("REFUSED delete: name={name:?} - a pull into it is running"));
            return Err(Response::detail(409, &format!("A download into '{name}' is running; wait for it to finish, then delete.")));
        }
        Ok(())
    }

    /// Remove what a pull that never finished left behind (its record and a
    /// partial folder with no config.json). Only for unfinished records; a
    /// symlink is never followed.
    fn clear_unfinished_pull(&self, name: &str) -> Result<bool, Refusal> {
        let _records = safety::records_lock();
        let records = self.paths.read_pull_records()?;
        let Some(rec) = records.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone()) else { return Ok(false) };
        if rec.as_object().is_none() || rec.get("status").and_then(Value::as_str) == Some("complete") {
            return Ok(false);
        }
        let path = self.paths.models_dir.join(name);
        if let Ok(m) = std::fs::symlink_metadata(&path) {
            if m.file_type().is_symlink() {
                return Ok(false);
            }
            if !(m.is_dir() && self.paths.is_direct_child(&path)) {
                return Ok(false);
            }
            self.log.info(&format!("Deleting unfinished pull folder {name:?} at {}", path.display()));
            std::fs::remove_dir_all(&path).map_err(|e| Refusal::Unsafe(format!("Could not delete {name}: {e}")))?;
        }
        self.paths.save_pull_record_locked(name, None)?;
        Ok(true)
    }

    fn api_delete(&self, req: &Request) -> Response {
        let body = match body_json(req) {
            Ok(b) => b,
            Err(r) => return r,
        };
        let name = match str_field(&body, "name") {
            Ok(n) => n,
            Err(r) => return r,
        };
        if let Some(p) = safety::model_name_problem(&name) {
            self.log.warn(&format!("REFUSED delete: name={name:?} - {p}"));
            return Response::detail(400, &format!("Refused delete of {name:?}: {p} (models must be inside {}).", self.paths.models_dir.display()));
        }
        if let Err(r) = self.refuse_if_pull_running(&name) {
            return r;
        }
        let located = self.paths.locate_model(&self.log, &name, "delete").and_then(|(path, _)| {
            if std::fs::symlink_metadata(&path).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
                self.log.warn(&format!("REFUSED delete: name={name:?} - it is a symlink"));
                return Err(Refusal::Unsafe(format!("Refused delete of {name:?}: it is a symlink; remove the link by hand if you mean to.")));
            }
            let real = safety::resolve(&path);
            if !self.paths.is_direct_child(&real) {
                self.log.warn(&format!("REFUSED delete: name={name:?} - outside the models folder"));
                return Err(Refusal::Unsafe(format!("Refused delete of {name:?}: it resolves to a location outside the models folder {}.", self.paths.models_dir.display())));
            }
            // don't delete if its record can't be removed afterwards
            self.paths.read_pull_records()?;
            Ok(real)
        });
        let real = match located {
            Ok(r) => r,
            Err(Refusal::NotFound(_)) => {
                self.unload(&name); // files already gone: still free the memory
                if let Err(r) = self.refuse_if_pull_running(&name) {
                    return r;
                }
                return match self.clear_unfinished_pull(&name) {
                    Ok(true) => Response::json(200, &Value::obj([("status", Value::str("deleted")), ("model", Value::str(name))])),
                    Ok(false) => Response::detail(404, &format!("Model not found: {name}")),
                    Err(Refusal::RecordsUnreadable(m)) => Response::detail(409, &m),
                    Err(r) => Response::detail(500, r.message()),
                };
            }
            Err(r) => return Response::detail(r.status(), r.message()),
        };
        self.unload(&name);
        if let Err(r) = self.refuse_if_pull_running(&name) {
            return r;
        }
        self.log.info(&format!("Deleting model {name:?} at {}", real.display()));
        let res = if real.is_dir() { std::fs::remove_dir_all(&real) } else { std::fs::remove_file(&real) };
        if let Err(e) = res {
            return Response::detail(500, &format!("Could not delete {name}: {e}"));
        }
        let folder = real.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if let Err(r) = self.paths.save_pull_record(&folder, None) {
            return Response::detail(r.status(), r.message());
        }
        Response::json(200, &Value::obj([("status", Value::str("deleted")), ("model", Value::str(name))]))
    }

    // ------------------------------------------------------------ chat

    fn chat_completions(&self, req: &Request) -> Response {
        let body = match body_json(req) {
            Ok(b) => b,
            Err(_) => return Response::openai_error(400, "the request body is not valid JSON", "invalid_request_error"),
        };
        let parsed = match parse_chat_request(&body, &self.limits) {
            Ok(p) => p,
            Err(msg) => return Response::openai_error(400, &msg, "invalid_request_error"),
        };
        let model = match self.ensure_loaded(&parsed.model, "chat") {
            Ok(m) => m,
            Err(r) => {
                // keep the status, use the OpenAI error shape
                let status = r.status;
                let text = r.body_text();
                let msg = json::parse(&text).ok().and_then(|v| v.get("detail").and_then(Value::as_str).map(str::to_string)).unwrap_or(text);
                return Response::openai_error(status, &msg, if status == 404 { "not_found_error" } else { "invalid_request_error" });
            }
        };
        let sub = match model.submit(parsed.request.clone()) {
            Ok(s) => s,
            Err(e) => {
                let status = if e.kind == ErrorKind::Limit { 429 } else { 400 };
                return Response::openai_error(status, &e.message, "invalid_request_error");
            }
        };
        let id = format!("chatcmpl-{:x}{:x}", now_secs(), rand_id());
        if parsed.stream {
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(64);
            let model_name = parsed.model.clone();
            let include_usage = parsed.include_usage;
            std::thread::Builder::new()
                .name("squatchserve-stream".into())
                .spawn(move || stream_events(sub, tx, id, model_name, include_usage))
                .expect("spawn stream thread");
            return Response { status: 200, content_type: "text/event-stream", body: Body::Stream(rx) };
        }
        // non-streaming: wait for the result
        loop {
            match sub.events.recv() {
                Ok(Event::Done(r)) => return Response::json(200, &completion_json(&id, &parsed.model, &r)),
                Ok(Event::Error(e)) => {
                    let status = match e.kind {
                        ErrorKind::Limit => 400,
                        ErrorKind::Invalid => 400,
                        _ => 500,
                    };
                    return Response::openai_error(status, &e.message, if status == 400 { "invalid_request_error" } else { "server_error" });
                }
                Ok(_) => continue,
                Err(_) => return Response::openai_error(500, "the engine stopped before finishing", "server_error"),
            }
        }
    }
}

fn rand_id() -> u64 {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(0);
    let mut x = n ^ 0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 32;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^ (x >> 33)
}

struct PullJob {
    paths: Paths,
    log: Arc<Log>,
    hub: Arc<dyn Hub>,
    pulls: Arc<Mutex<BTreeSet<String>>>,
    model_id: String,
    folder: String,
    local: PathBuf,
    record: Value,
}

impl PullJob {
    fn run(&self) -> Result<(), String> {
        // the folder is released however this ends, panics included
        struct Release<'a>(&'a PullJob);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.pulls.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.0.folder);
            }
        }
        let _release = Release(self);
        let r = self.run_inner();
        if let Err(e) = &r {
            self.log.error(&format!("Pull of {:?} failed: {e}", self.model_id));
        }
        r
    }

    fn run_inner(&self) -> Result<(), String> {
        let local = &self.local;
        if std::fs::symlink_metadata(local).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
            return Err(format!("{} is a symlink; remove it and pull again", self.folder));
        }
        if local.exists() {
            let links = safety::find_symlinks(local);
            if !links.is_empty() {
                return Err(format!("{} contains symlinks or special files ({}); delete the folder and pull again", self.folder, links.join(", ")));
            }
        }
        // One fixed commit for the download and the check
        let revision = self.hub.revision(&self.model_id)?;
        let files = self.hub.file_hashes(&self.model_id, &revision)?;
        self.hub.download(&self.model_id, &revision, local, &files)?;
        let fingerprint = safety::verify_against_repo_and_fingerprint(&self.log, &self.model_id, local, &files)?;
        // The model may have been deleted or re-pulled meanwhile: only complete our own record
        let _records = safety::records_lock();
        let current = self.paths.read_pull_records().map_err(|r| r.message().to_string())?;
        let cur = current.iter().find(|(k, _)| *k == self.folder).map(|(_, v)| v);
        let ours = cur.is_some_and(|c| c.get("started_at") == self.record.get("started_at") && c.get("repo_id") == self.record.get("repo_id"));
        if !ours {
            return Err(format!("the pull record for {} changed during the download (deleted?); not marking it complete", self.folder));
        }
        let mut rec = self.record.clone();
        rec.set("revision", Value::str(revision));
        rec.set("status", Value::str("complete"));
        rec.set("pulled_at", Value::str(iso_now()));
        rec.set("fingerprint", Value::str(fingerprint));
        self.paths.save_pull_record_locked(&self.folder, Some(rec)).map_err(|r| r.message().to_string())?;
        self.log.info(&format!("Pulled {:?} into {:?}", self.model_id, self.folder));
        Ok(())
    }
}

// ---------------------------------------------------------------- OpenAI chat format

#[derive(Clone)]
pub struct ChatRequest {
    pub model: String,
    pub request: GenRequest,
    pub stream: bool,
    pub include_usage: bool,
}

fn num(v: &Value, key: &str) -> Result<Option<f64>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_f64().map(Some).ok_or_else(|| format!("{key} must be a number")),
    }
}

/// Turn an OpenAI chat request into a generation request.
pub fn parse_chat_request(body: &Value, limits: &Limits) -> Result<ChatRequest, String> {
    let model = body.get("model").and_then(Value::as_str).ok_or("field \"model\" (a string) is required")?.to_string();
    let messages = body.get("messages").and_then(Value::as_array).ok_or("field \"messages\" (a list) is required")?.clone();
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let tool_choice_none = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools = match body.get("tools") {
        None | Some(Value::Null) => None,
        Some(Value::Array(t)) if !tool_choice_none => Some(t.clone()),
        Some(Value::Array(_)) => None,
        Some(_) => return Err("tools must be a list".into()),
    };
    let kwargs = body.get("chat_template_kwargs").cloned().unwrap_or(Value::Object(vec![]));
    let enable_thinking = kwargs.get("enable_thinking").and_then(Value::as_bool);
    let effort_s = body.get("reasoning_effort").and_then(Value::as_str).or_else(|| kwargs.get("reasoning_effort").and_then(Value::as_str));
    let effort = match effort_s {
        Some(s) => Some(ReasoningEffort::parse(s).map_err(|e| e.message)?),
        None => None,
    };
    let preserve_thinking = kwargs.get("preserve_thinking").and_then(Value::as_bool).unwrap_or(true);
    let resolved = ReasoningEffort::resolve(enable_thinking, effort).map_err(|e| e.message)?;

    // Sampling: Qwen's recommendation for this mode, then the caller's values.
    let given = ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed"]
        .iter()
        .any(|k| body.get(k).is_some_and(|v| !v.is_null()));
    let sampling = if given {
        let mut p = SamplingParams::for_thinking(resolved.thinking());
        if let Some(t) = num(body, "temperature")? {
            p.temperature = t as f32;
        }
        if let Some(t) = num(body, "top_p")? {
            p.top_p = t as f32;
        }
        if let Some(t) = num(body, "top_k")? {
            p.top_k = if t < 0.0 { 0 } else { t as usize };
        }
        if let Some(t) = num(body, "min_p")? {
            p.min_p = t as f32;
        }
        let presence = num(body, "presence_penalty")?;
        if let Some(t) = presence {
            p.presence_penalty = t as f32;
        }
        if let Some(t) = num(body, "frequency_penalty")? {
            p.frequency_penalty = t as f32;
        }
        if let Some(t) = num(body, "repetition_penalty")? {
            p.repetition_penalty = t as f32;
        }
        if let Some(Value::Number(n)) = body.get("seed") {
            p.seed = Some(n.as_f64() as i64 as u64);
        }
        // Temperature 0 asks for greedy output. Qwen's non-thinking default
        // presence penalty (1.5) would make it a sampled request, which
        // changes the text and keeps it off the greedy-only drafter
        // (DFlash2 for code), so drop it unless the caller set one.
        if p.temperature == 0.0 && presence.is_none() {
            p.presence_penalty = 0.0;
        }
        p.validate().map_err(|e| e.message)?;
        Some(p)
    } else {
        None
    };
    let max_tokens = match num(body, "max_completion_tokens")?.or(num(body, "max_tokens")?) {
        Some(m) if m >= 1.0 && m <= limits.max_tokens_cap as f64 => m as usize,
        Some(_) => return Err(format!("max_tokens must be from 1 to {}", limits.max_tokens_cap)),
        None => limits.default_max_tokens,
    };
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        Some(_) => return Err("stop must be a string or a list of strings".into()),
    };
    if stop.iter().any(|s: &String| s.is_empty()) {
        return Err("stop strings must not be empty".into());
    }
    let n = body.get("n").and_then(Value::as_i64).unwrap_or(1);
    if n != 1 {
        return Err("only n = 1 is supported".into());
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    Ok(ChatRequest {
        model,
        request: GenRequest {
            messages,
            tools,
            chat: ChatOptions { add_generation_prompt: true, enable_thinking, reasoning_effort: effort, preserve_thinking },
            sampling,
            max_tokens,
            stop,
        },
        stream,
        include_usage,
    })
}

fn tool_calls_json(r: &GenResult) -> Value {
    Value::Array(
        r.parsed
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, tc)| {
                Value::obj([
                    ("id", Value::str(format!("call_{:x}_{i}", rand_id()))),
                    ("type", Value::str("function")),
                    ("function", Value::obj([("name", Value::str(tc.name.clone())), ("arguments", Value::str(json::to_string(&tc.arguments)))])),
                ])
            })
            .collect(),
    )
}

fn finish_reason(r: &GenResult) -> &'static str {
    if !r.parsed.tool_calls.is_empty() && r.finish == FinishReason::Stop {
        "tool_calls"
    } else {
        r.finish.as_str()
    }
}

fn usage_json(r: &GenResult) -> Value {
    Value::obj([
        ("prompt_tokens", Value::int(r.prompt_tokens as i64)),
        ("completion_tokens", Value::int(r.output_ids.len() as i64)),
        ("total_tokens", Value::int((r.prompt_tokens + r.output_ids.len()) as i64)),
    ])
}

pub fn completion_json(id: &str, model: &str, r: &GenResult) -> Value {
    let mut msg = Value::obj([("role", Value::str("assistant")), ("content", r.parsed.content.clone().map(Value::str).unwrap_or(Value::Null))]);
    if let Some(rc) = &r.parsed.reasoning_content {
        msg.set("reasoning_content", Value::str(rc.clone()));
    }
    if !r.parsed.tool_calls.is_empty() {
        msg.set("tool_calls", tool_calls_json(r));
    }
    Value::obj([
        ("id", Value::str(id)),
        ("object", Value::str("chat.completion")),
        ("created", Value::int(now_secs())),
        ("model", Value::str(model)),
        ("choices", Value::Array(vec![Value::obj([("index", Value::int(0)), ("message", msg), ("finish_reason", Value::str(finish_reason(r)))])])),
        ("usage", usage_json(r)),
    ])
}

fn sse(v: &Value) -> Vec<u8> {
    format!("data: {}\n\n", json::to_string(v)).into_bytes()
}

fn chunk(id: &str, model: &str, delta: Value, finish: Option<&str>) -> Value {
    Value::obj([
        ("id", Value::str(id)),
        ("object", Value::str("chat.completion.chunk")),
        ("created", Value::int(now_secs())),
        ("model", Value::str(model)),
        ("choices", Value::Array(vec![Value::obj([("index", Value::int(0)), ("delta", delta), ("finish_reason", finish.map(Value::str).unwrap_or(Value::Null))])])),
    ])
}

/// Turn engine events into Server-Sent Events. Stops the generation if the
/// client goes away (the send fails).
fn stream_events(sub: Submission, tx: SyncSender<Vec<u8>>, id: String, model: String, include_usage: bool) {
    // A client that goes away, or stops reading for 2 minutes, cancels the request.
    let send = |mut b: Vec<u8>| -> bool {
        let deadline = Instant::now() + std::time::Duration::from_secs(120);
        loop {
            match tx.try_send(b) {
                Ok(()) => return true,
                Err(mpsc::TrySendError::Full(back)) if Instant::now() < deadline => {
                    b = back;
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => {
                    sub.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    return false;
                }
            }
        }
    };
    if !send(sse(&chunk(&id, &model, Value::obj([("role", Value::str("assistant")), ("content", Value::str(""))]), None))) {
        return;
    }
    // The engine streams no content once a tool call starts; the parsed tool
    // calls are sent with the result.
    for ev in sub.events.iter() {
        match ev {
            Event::Started { .. } => {}
            Event::Text { text, reasoning } => {
                let key = if reasoning { "reasoning_content" } else { "content" };
                if !send(sse(&chunk(&id, &model, Value::obj([(key, Value::str(text))]), None))) {
                    return;
                }
            }
            Event::Done(r) => {
                if !r.parsed.tool_calls.is_empty() {
                    let mut calls = tool_calls_json(&r);
                    if let Value::Array(items) = &mut calls {
                        for (i, c) in items.iter_mut().enumerate() {
                            c.set("index", Value::int(i as i64));
                        }
                    }
                    if !send(sse(&chunk(&id, &model, Value::obj([("tool_calls", calls)]), None))) {
                        return;
                    }
                }
                if !send(sse(&chunk(&id, &model, Value::Object(vec![]), Some(finish_reason(&r))))) {
                    return;
                }
                if include_usage {
                    // as OpenAI does: a last chunk with no choices, carrying the usage
                    let mut u = chunk(&id, &model, Value::Object(vec![]), None);
                    u.set("choices", Value::Array(vec![]));
                    u.set("usage", usage_json(&r));
                    if !send(sse(&u)) {
                        return;
                    }
                }
                let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                return;
            }
            Event::Error(e) => {
                let _ = tx.send(sse(&Value::obj([("error", Value::obj([("message", Value::str(e.message)), ("type", Value::str("server_error"))]))])));
                let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use squatchserve_core::spec::plain_greedy;

    fn sampling(body: &str) -> SamplingParams {
        let v = json::parse(body).unwrap();
        parse_chat_request(&v, &Limits::default()).unwrap().request.sampling.unwrap()
    }

    const MSG: &str = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    const NO_THINK: &str = r#""chat_template_kwargs":{"enable_thinking":false}"#;

    fn non_thinking(extra: &str) -> SamplingParams {
        sampling(&format!("{{{MSG},{NO_THINK},{extra}}}"))
    }

    #[test]
    fn temperature_zero_is_plain_greedy() {
        for extra in [r#""temperature":0"#, r#""temperature":0.0"#, r#""temperature":0,"presence_penalty":null"#, r#""temperature":0,"presence_penalty":0"#] {
            let p = non_thinking(extra);
            assert_eq!(p.presence_penalty, 0.0, "{extra}");
            assert!(plain_greedy(&p), "{extra}");
        }
        // Thinking on: its default penalty is already 0.
        assert!(plain_greedy(&sampling(&format!("{{{MSG},\"temperature\":0}}"))));
    }

    #[test]
    fn temperature_zero_keeps_penalties_the_caller_set() {
        let p = non_thinking(r#""temperature":0,"presence_penalty":1.25"#);
        assert_eq!(p.presence_penalty, 1.25);
        assert!(!plain_greedy(&p));
        for extra in [r#""temperature":0,"frequency_penalty":0.5"#, r#""temperature":0,"repetition_penalty":1.25"#] {
            let p = non_thinking(extra);
            assert_eq!(p.presence_penalty, 0.0, "{extra}");
            assert!(!plain_greedy(&p), "{extra}");
        }
    }

    #[test]
    fn sampled_requests_keep_qwens_default_presence_penalty() {
        assert_eq!(non_thinking(r#""temperature":0.7"#).presence_penalty, 1.5);
    }
}
