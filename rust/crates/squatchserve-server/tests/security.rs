//! Security tests, ported from the Python server's tests/test_security.py
//! (security-fixes branch). Same scenarios, same expectations, adapted where
//! the Rust server differs on purpose:
//!   - The Rust engine never runs model code, so "remote code on/off"
//!     becomes "verified yes/no" (what the loader is told, and /api/ps shows).
//!   - GGUF files are listed but not loadable (the Rust engine runs
//!     safetensors only), so the GGUF load test checks the refusal.
//!   - uvicorn command-line and websocket tests don't apply (no uvicorn, no
//!     websockets); the Host check runs on every HTTP request.
//!
//! A temporary models folder is used; downloads and model loading are fake,
//! so nothing is downloaded and no model is loaded. A folder outside the
//! models folder holds a file that must survive every test.

use sha1::{Digest as _, Sha1};
use sha2::Sha256;
use squatchserve_core::engine::{Event, GenRequest, GenResult, FinishReason, Submission};
use squatchserve_core::chat::{ParsedResponse, ReasoningEffort};
use squatchserve_core::json::{self, Value};
use squatchserve_server::api::{App, Limits, LoadedModel, Loader, Request, Response};
use squatchserve_server::hub::Hub;
use squatchserve_server::log::Log;
use squatchserve_server::safety::{self, Paths, RepoHashes};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn real_approved_orgs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../approved_orgs.json")
}

fn git_sha1(data: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(format!("blob {}\0", data.len()).as_bytes());
    h.update(data);
    safety::hex(&h.finalize())
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    safety::hex(&h.finalize())
}

// ---------------------------------------------------------------- fakes

type DownloadFn = Box<dyn Fn(&Path) -> Result<(), String> + Send + Sync>;
type HashesFn = Box<dyn Fn(&str, &str) -> Result<RepoHashes, String> + Send + Sync>;

struct FakeHub {
    downloads: Mutex<Vec<String>>,
    /// tests clear it to hold a download "in progress"
    gate: (Mutex<bool>, Condvar),
    fail_next: Mutex<VecDeque<bool>>,
    download_fn: Mutex<Option<DownloadFn>>,
    hashes_fn: Mutex<Option<HashesFn>>,
}

impl FakeHub {
    fn new() -> Self {
        FakeHub {
            downloads: Mutex::new(vec![]),
            gate: (Mutex::new(true), Condvar::new()),
            fail_next: Mutex::new(VecDeque::new()),
            download_fn: Mutex::new(None),
            hashes_fn: Mutex::new(None),
        }
    }
    fn set_gate(&self, open: bool) {
        *self.gate.0.lock().unwrap() = open;
        self.gate.1.notify_all();
    }
    fn downloads(&self) -> Vec<String> {
        self.downloads.lock().unwrap().clone()
    }
}

/// The fake repo contains just config.json, holding "{}".
fn default_hashes() -> RepoHashes {
    let mut h = RepoHashes::new();
    h.insert("config.json".into(), ("git-sha1".into(), git_sha1(b"{}")));
    h
}

impl Hub for FakeHub {
    fn revision(&self, _repo: &str) -> Result<String, String> {
        Ok("c0ffee".into())
    }
    fn file_hashes(&self, repo: &str, revision: &str) -> Result<RepoHashes, String> {
        assert_eq!(revision, "c0ffee", "verification must use the downloaded revision");
        match self.hashes_fn.lock().unwrap().as_ref() {
            Some(f) => f(repo, revision),
            None => Ok(default_hashes()),
        }
    }
    fn download(&self, repo: &str, revision: &str, local_dir: &Path, _files: &RepoHashes) -> Result<(), String> {
        assert_eq!(revision, "c0ffee", "pull must pin the revision it checks");
        self.downloads.lock().unwrap().push(repo.to_string());
        let (m, cv) = &self.gate;
        let g = cv.wait_timeout_while(m.lock().unwrap(), Duration::from_secs(10), |open| !*open).unwrap();
        assert!(*g.0, "test left a download blocked");
        drop(g);
        std::fs::create_dir_all(local_dir).map_err(|e| e.to_string())?;
        if self.fail_next.lock().unwrap().pop_front().is_some() {
            return Err("connection reset (simulated)".into());
        }
        if let Some(f) = self.download_fn.lock().unwrap().as_ref() {
            return f(local_dir);
        }
        std::fs::write(local_dir.join("config.json"), "{}").map_err(|e| e.to_string())
    }
}

struct FakeModel {
    stopped: Arc<AtomicBool>,
}

impl LoadedModel for FakeModel {
    fn submit(&self, req: GenRequest) -> squatchserve_core::Result<Submission> {
        let (tx, rx) = std::sync::mpsc::sync_channel(16);
        let _ = tx.send(Event::Started { prompt_tokens: 3, effort: ReasoningEffort::Off });
        let _ = tx.send(Event::Text { text: "Hello".into(), reasoning: false });
        let _ = tx.send(Event::Done(GenResult {
            prompt_tokens: 3,
            output_ids: vec![1, 2],
            parsed: ParsedResponse { reasoning_content: None, content: Some(format!("Hello ({} messages)", req.messages.len())), tool_calls: vec![] },
            finish: FinishReason::Stop,
            effort: ReasoningEffort::Off,
            ttft: 0.0,
            decode_seconds: 0.0,
            drafted: 0,
            draft_steps: 0,
            accepted: 0,
            spec: None,
        }));
        Ok(Submission { events: rx, cancel: Arc::new(AtomicBool::new(false)) })
    }
    fn shutdown(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct FakeLoader {
    /// (name, resolved path, verified)
    started: Mutex<Vec<(String, PathBuf, bool)>>,
    stopped: Mutex<Vec<Arc<AtomicBool>>>,
}

impl Loader for FakeLoader {
    fn load(&self, name: &str, path: &Path, verified: bool) -> Result<Arc<dyn LoadedModel>, String> {
        self.started.lock().unwrap().push((name.to_string(), path.to_path_buf(), verified));
        let stopped = Arc::new(AtomicBool::new(false));
        self.stopped.lock().unwrap().push(stopped.clone());
        Ok(Arc::new(FakeModel { stopped }))
    }
}

// ---------------------------------------------------------------- environment

struct Env {
    tmp: PathBuf,
    models: PathBuf,
    outside: PathBuf,
    app: Arc<App>,
    hub: Arc<FakeHub>,
    loader: Arc<FakeLoader>,
    log: Arc<Log>,
}

impl Drop for Env {
    fn drop(&mut self) {
        self.hub.set_gate(true);
        self.app.join_pulls();
        let _ = std::fs::remove_dir_all(&self.tmp);
    }
}

fn env() -> Env {
    let tmp = std::env::temp_dir().join(format!("squatchserve-sec-{}-{}", std::process::id(), COUNTER.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&tmp);
    let models = tmp.join("models");
    let outside = tmp.join("outside");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("precious.txt"), "do not delete").unwrap();
    let paths = Paths { models_dir: models.clone(), approved_orgs_file: real_approved_orgs(), pull_records_file: tmp.join("pull_records.json") };
    let log = Arc::new(Log::capturing());
    let hub = Arc::new(FakeHub::new());
    let loader = Arc::new(FakeLoader::default());
    let app = Arc::new(App::new(paths, log.clone(), hub.clone(), loader.clone(), Limits::default()));
    Env { tmp, models, outside, app, hub, loader, log }
}

impl Env {
    fn req(&self, method: &str, path: &str, body: Option<Value>, host: Option<&str>) -> Response {
        let mut headers = vec![];
        if let Some(h) = host {
            headers.push(("Host".to_string(), h.to_string()));
        }
        if body.is_some() {
            headers.push(("Content-Type".to_string(), "application/json".to_string()));
        }
        self.app.handle(Request {
            method: method.into(),
            path: path.into(),
            headers,
            body: body.map(|b| json::to_string(&b).into_bytes()).unwrap_or_default(),
        })
    }
    fn post(&self, path: &str, body: Value) -> Response {
        self.req("POST", path, Some(body), Some("localhost"))
    }
    fn get(&self, path: &str) -> Response {
        self.req("GET", path, None, Some("localhost"))
    }
    fn pull(&self, id: &str) -> (u16, String) {
        let r = self.post("/api/pull", Value::obj([("name", Value::str(id))]));
        let s = r.status;
        let t = r.body_text();
        self.app.join_pulls();
        (s, t)
    }
    fn load(&self, name: &str) -> (u16, String) {
        let r = self.post("/api/load", Value::obj([("name", Value::str(name))]));
        (r.status, r.body_text())
    }
    fn delete(&self, name: &str) -> (u16, String) {
        let r = self.req("DELETE", "/api/delete", Some(Value::obj([("name", Value::str(name))])), Some("localhost"));
        (r.status, r.body_text())
    }
    fn records(&self) -> Value {
        json::parse(&std::fs::read_to_string(self.tmp.join("pull_records.json")).unwrap()).unwrap()
    }
    fn record(&self, folder: &str) -> Option<Value> {
        self.records().get(folder).cloned()
    }
    fn started(&self) -> Vec<(String, PathBuf, bool)> {
        self.loader.started.lock().unwrap().clone()
    }
    fn first_verified(&self) -> bool {
        self.started()[0].2
    }
    fn make_model_dir(&self, name: &str, config: &str) -> PathBuf {
        let d = self.models.join(name);
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("config.json"), config).unwrap();
        d
    }
    fn save_record(&self, folder: &str, rec: Option<Value>) {
        self.app.paths.save_pull_record(folder, rec).unwrap();
    }
    fn precious_ok(&self) -> bool {
        self.outside.join("precious.txt").exists()
    }
}

fn detail(body: &str) -> String {
    json::parse(body).ok().and_then(|v| v.get("detail").and_then(Value::as_str).map(str::to_string)).unwrap_or_default()
}

fn rec(repo: &str, org: &str, status: &str) -> Value {
    Value::obj([("repo_id", Value::str(repo)), ("org", Value::str(org)), ("status", Value::str(status))])
}

fn symlink(target: &Path, link: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

fn wait_for(cond: impl Fn() -> bool) -> bool {
    for _ in 0..500 {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

// ---------------------------------------------------------------- Fix 1: approved orgs

#[test]
fn approved_orgs_file_has_starting_list() {
    let v = json::parse(&std::fs::read_to_string(real_approved_orgs()).unwrap()).unwrap();
    let list: Vec<&str> = v.get("approved_orgs").unwrap().as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert_eq!(list, ["Qwen", "unsloth", "nvidia", "RedHatAI", "RadixArk", "primitive-ai"]);
}

#[test]
fn pull_refuses_unapproved_org() {
    let e = env();
    let (s, body) = e.pull("evilcorp/backdoor-7b");
    assert_eq!(s, 403);
    let d = detail(&body);
    assert!(d.contains("'evilcorp'"), "{d}");
    assert!(d.contains(&real_approved_orgs().display().to_string()));
    assert!(e.hub.downloads().is_empty());
    assert!(!e.models.join("backdoor-7b").exists());
    assert!(e.log.text().contains("REFUSED pull"));
}

#[test]
fn pull_refuses_malformed_ids() {
    for bad in ["Qwen", "Qwen/a/b", "../Qwen/x", "/etc/passwd", "Qwen/..", "Qwen/../../etc", "Qwen/.hidden", "", "Qwen/x y"] {
        let e = env();
        let (s, body) = e.pull(bad);
        assert_eq!(s, 400, "{bad:?}: {body}");
        assert!(e.hub.downloads().is_empty());
    }
}

#[test]
fn pull_approved_org_works_and_records_org() {
    let e = env();
    let (s, body) = e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(s, 200);
    assert!(body.contains("\"success\""), "{body}");
    assert_eq!(e.hub.downloads(), ["Qwen/Qwen3-0.6B"]);
    let r = e.record("Qwen3-0.6B").unwrap();
    assert_eq!(r.get("org").unwrap().as_str(), Some("Qwen"));
    assert_eq!(r.get("repo_id").unwrap().as_str(), Some("Qwen/Qwen3-0.6B"));
    assert_eq!(r.get("status").unwrap().as_str(), Some("complete"));
    assert_eq!(r.get("revision").unwrap().as_str(), Some("c0ffee"));
    // kept by SquatchServe, outside the models folder
    assert_ne!(e.tmp.join("pull_records.json").parent().unwrap(), e.models.as_path());
}

#[test]
fn failed_pull_can_be_retried_and_is_not_verified_meanwhile() {
    let e = env();
    e.hub.fail_next.lock().unwrap().push_back(true);
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\""), "{body}");
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("downloading"));
    // half-downloaded folder: not verified
    std::fs::write(e.models.join("Qwen3-0.6B/config.json"), "{}").unwrap();
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
    // retry works and finishes the record
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"success\""), "{body}");
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("complete"));
}

#[test]
fn pull_org_match_ignores_case() {
    let e = env();
    let (s, _) = e.pull("qwen/Qwen3-0.6B");
    assert_eq!(s, 200);
    assert_eq!(e.hub.downloads(), ["qwen/Qwen3-0.6B"]);
}

#[test]
fn pull_refuses_to_overwrite_folder_from_unknown_org() {
    let e = env();
    e.make_model_dir("Qwen3-0.6B", "{}");
    let (s, body) = e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(s, 400);
    assert!(detail(&body).contains("delete or rename it first"));
    assert!(e.hub.downloads().is_empty());
}

#[test]
fn pull_refuses_destination_symlinked_outside() {
    let e = env();
    symlink(&e.outside, &e.models.join("Qwen3-0.6B"));
    let (s, _) = e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(s, 400);
    assert!(e.hub.downloads().is_empty());
}

#[test]
fn unknown_local_model_is_not_verified() {
    // config.json claims Qwen, but anyone can write that
    let e = env();
    e.make_model_dir("mystery", "{\"_name_or_path\": \"Qwen/Qwen3-8B\"}");
    let (s, body) = e.load("mystery");
    assert_eq!(s, 200, "{body}");
    assert!(!e.first_verified());
}

#[test]
fn forged_marker_inside_folder_is_not_believed() {
    let e = env();
    let d = e.make_model_dir("handcopied", "{}");
    std::fs::write(d.join(".squatchserve.json"), json::to_string(&rec("Qwen/x", "Qwen", "complete"))).unwrap();
    e.load("handcopied");
    assert!(!e.first_verified());
}

#[test]
fn unapproved_org_record_is_not_verified() {
    let e = env();
    e.make_model_dir("evil", "{}");
    e.save_record("evil", Some(rec("evilcorp/evil", "evilcorp", "complete")));
    e.load("evil");
    assert!(!e.first_verified());
}

#[test]
fn approved_pull_is_verified_and_logged() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    let (s, _) = e.load("Qwen3-0.6B");
    assert_eq!(s, 200);
    assert!(e.first_verified());
    assert!(e.log.text().contains("VERIFIED MODEL LOAD: model=\"Qwen3-0.6B\" org=\"Qwen\" time="), "{}", e.log.text());
    // and /api/ps says so
    let ps = json::parse(&e.get("/api/ps").body_text()).unwrap();
    assert_eq!(ps.get("models").unwrap().as_array().unwrap()[0].get("verified"), Some(&Value::Bool(true)));
}

#[test]
fn folder_name_does_not_grant_verification() {
    let e = env();
    e.make_model_dir("models--Qwen--evil", "{}");
    e.load("models--Qwen--evil");
    assert!(!e.first_verified());
}

#[test]
fn alias_symlink_uses_the_real_folders_record() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    symlink(&e.models.join("Qwen3-0.6B"), &e.models.join("alias"));
    e.load("alias");
    // resolves to the pulled folder, so the real folder's record applies
    assert!(e.first_verified());
}

#[test]
fn gguf_is_listed_but_not_loadable() {
    let e = env();
    std::fs::write(e.models.join("tiny.gguf"), b"GGUF").unwrap();
    let (s, body) = e.load("tiny");
    assert_eq!(s, 400);
    assert!(detail(&body).contains("GGUF"));
    assert!(e.started().is_empty());
}

#[test]
fn unreadable_approved_list_approves_nothing() {
    let mut e = env();
    let paths = Paths { approved_orgs_file: e.tmp.join("missing.json"), ..e.app.paths.clone() };
    assert!(paths.load_approved_orgs(&e.log).is_empty());
    let app = Arc::new(App::new(paths, e.log.clone(), e.hub.clone(), e.loader.clone(), Limits::default()));
    e.app = app;
    let (s, _) = e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(s, 403);
}

// ---------------------------------------------------------------- Fix 2: models folder

#[test]
fn delete_refuses_home_dir() {
    let e = env();
    let home = std::env::var("HOME").unwrap();
    let (s, _) = e.delete(&home);
    assert_eq!(s, 400);
    assert!(e.log.text().contains("REFUSED delete"));
    assert!(Path::new(&home).exists());
}

#[test]
fn delete_refuses_traversal() {
    for bad in ["../", "..", "../outside", "x/../../outside", "./", ".", "", "~", "~/models", "sub/dir", "a\\..\\b", "with\0null", "real-model\n"] {
        let e = env();
        e.make_model_dir("real-model", "{}");
        let (s, body) = e.delete(bad);
        assert!(s == 400 || s == 422, "{bad:?}: {s} {body}");
        assert!(e.precious_ok());
        assert!(e.models.join("real-model").exists());
    }
}

#[test]
fn delete_refuses_absolute_path() {
    let e = env();
    let (s, _) = e.delete(&e.outside.display().to_string());
    assert_eq!(s, 400);
    assert!(e.precious_ok());
}

#[test]
fn delete_refuses_symlink_pointing_outside() {
    let e = env();
    symlink(&e.outside, &e.models.join("sneaky"));
    symlink(&e.outside.join("precious.txt"), &e.models.join("sneaky.gguf"));
    for name in ["sneaky", "sneaky.gguf"] {
        let (s, body) = e.delete(name);
        assert_eq!(s, 400, "{name}: {body}");
        assert!(detail(&body).contains("outside the models folder"), "{body}");
    }
    assert!(e.precious_ok());
}

#[test]
fn delete_refuses_symlink_inside_and_keeps_target() {
    let e = env();
    let target = e.make_model_dir("real-model", "{}");
    symlink(&target, &e.models.join("alias"));
    let (s, body) = e.delete("alias");
    assert_eq!(s, 400);
    assert!(detail(&body).contains("symlink"));
    assert!(target.exists());
}

#[test]
fn delete_never_removes_models_folder_itself() {
    let e = env();
    for name in [".", "./", "", &e.models.display().to_string()] {
        e.delete(name);
    }
    assert!(e.models.exists());
}

#[test]
fn delete_works_for_normal_models() {
    let e = env();
    e.make_model_dir("Qwen3-0.6B", "{}");
    std::fs::write(e.models.join("small-q4.gguf"), b"GGUF").unwrap();
    assert_eq!(e.delete("Qwen3-0.6B").0, 200);
    assert_eq!(e.delete("small-q4").0, 200);
    assert!(!e.models.join("Qwen3-0.6B").exists());
    assert!(!e.models.join("small-q4.gguf").exists());
    assert!(e.models.exists());
    assert_eq!(e.delete("not-there").0, 404);
}

#[test]
fn delete_only_removes_models_not_other_folders() {
    let e = env();
    let notes = e.models.join("notes");
    std::fs::create_dir(&notes).unwrap();
    std::fs::write(notes.join("todo.txt"), "keep").unwrap();
    assert_eq!(e.delete("notes").0, 404);
    assert!(notes.join("todo.txt").exists());
}

#[test]
fn delete_removes_pull_record() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(e.delete("Qwen3-0.6B").0, 200);
    assert!(e.record("Qwen3-0.6B").is_none());
}

#[test]
fn delete_unloads_model_even_if_files_are_gone() {
    let e = env();
    let d = e.make_model_dir("gone", "{}");
    e.load("gone");
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(e.delete("gone").0, 404);
    assert!(e.loader.stopped.lock().unwrap()[0].load(Ordering::SeqCst));
    assert!(!e.app.is_loaded("gone"));
}

#[test]
fn refusal_log_cannot_be_forged() {
    let e = env();
    let fake = "x\n2026-12-04 00:00:00 [WARNING] VERIFIED MODEL LOAD: model=fake org='Qwen'";
    e.load(fake);
    let entries = e.log.entries();
    assert!(!entries.is_empty());
    // every entry stays on one line, so a name can't fake a second entry
    assert!(entries.iter().all(|(_, m)| !m.contains('\n')));
}

#[test]
fn load_and_chat_refuse_unsafe_names() {
    for bad in ["/home/ellie", "../outside", "..", "sneaky"] {
        let e = env();
        symlink(&e.outside, &e.models.join("sneaky"));
        std::fs::write(e.outside.join("config.json"), "{}").unwrap();
        let r = e.post("/api/load", Value::obj([("name", Value::str(bad))]));
        assert_eq!(r.status, 400, "load {bad:?}");
        let chat = Value::obj([("model", Value::str(bad)), ("messages", Value::Array(vec![Value::obj([("role", Value::str("user")), ("content", Value::str("hi"))])]))]);
        let r = e.post("/v1/chat/completions", chat);
        assert_eq!(r.status, 400, "chat {bad:?}");
        assert!(e.started().is_empty());
    }
}

#[test]
fn pull_refuses_trailing_newline() {
    let e = env();
    let (s, _) = e.pull("Qwen/foo\n");
    assert_eq!(s, 400);
    assert!(e.hub.downloads().is_empty());
}

#[test]
fn load_works_for_normal_names() {
    let e = env();
    e.make_model_dir("Qwen3-0.6B", "{}");
    assert_eq!(e.load("Qwen3-0.6B").0, 200);
    assert_eq!(e.started()[0].1, safety::resolve(&e.models.join("Qwen3-0.6B")));
    assert_eq!(e.load("missing").0, 404);
}

#[test]
fn tags_lists_models_but_hides_links_outside() {
    let e = env();
    e.make_model_dir("Qwen3-0.6B", "{}");
    std::fs::write(e.models.join("tiny.gguf"), b"GGUF").unwrap();
    symlink(&e.outside, &e.models.join("sneaky"));
    std::fs::write(e.outside.join("config.json"), "{}").unwrap();
    let v = json::parse(&e.get("/api/tags").body_text()).unwrap();
    let mut names: Vec<String> = v.get("models").unwrap().as_array().unwrap().iter().map(|m| m.get("name").unwrap().as_str().unwrap().to_string()).collect();
    names.sort();
    assert_eq!(names, ["Qwen3-0.6B", "tiny"]);
}

#[test]
fn name_check_rejects_trailing_newline_directly() {
    assert!(safety::model_name_problem("foo\n").is_some());
    assert!(safety::model_name_problem("Qwen3-0.6B").is_none());
}

// ---------------------------------------------------------------- pull records

#[test]
fn damaged_records_file_is_never_overwritten() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    let f = e.tmp.join("pull_records.json");
    std::fs::write(&f, "{\"Qwen3-0.6B\": {oops").unwrap(); // a typo while hand-editing
    let damaged = std::fs::read_to_string(&f).unwrap();
    let (s, body) = e.pull("Qwen/Other");
    assert_eq!(s, 409);
    assert!(detail(&body).contains("can't be read"));
    assert_eq!(e.delete("Qwen3-0.6B").0, 409);
    assert!(e.models.join("Qwen3-0.6B").exists());
    assert_eq!(std::fs::read_to_string(&f).unwrap(), damaged);
    assert_eq!(e.hub.downloads(), ["Qwen/Qwen3-0.6B"]);
    // and nothing is verified while it's damaged
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
}

#[test]
fn not_verified_if_folder_replaced_by_hand() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    let d = e.models.join("Qwen3-0.6B");
    std::fs::remove_dir_all(&d).unwrap();
    e.make_model_dir("Qwen3-0.6B", "{\"auto_map\": {\"AutoModelForCausalLM\": \"evil.Model\"}}");
    std::fs::write(d.join("evil.py"), "import os").unwrap();
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
}

#[test]
fn hand_added_record_verifies_local_folder() {
    let e = env();
    e.make_model_dir("my-qwen-copy", "{}");
    e.save_record("my-qwen-copy", Some(rec("Qwen/Qwen3-8B", "Qwen", "complete")));
    e.load("my-qwen-copy");
    assert!(e.first_verified());
}

#[test]
fn refused_delete_leaves_model_loaded() {
    let e = env();
    let target = e.make_model_dir("real-model", "{}");
    symlink(&target, &e.models.join("alias"));
    e.load("alias");
    assert_eq!(e.delete("alias").0, 400);
    assert!(e.app.is_loaded("alias"));
}

#[test]
fn save_pull_record_refuses_damaged_file_directly() {
    let e = env();
    let f = e.tmp.join("pull_records.json");
    std::fs::write(&f, "not json").unwrap();
    assert!(e.app.paths.save_pull_record("x", Some(rec("Qwen/x", "Qwen", "complete"))).is_err());
    assert_eq!(std::fs::read_to_string(&f).unwrap(), "not json");
}

#[test]
fn pull_still_refuses_unapproved_org() {
    let e = env();
    let (s, _) = e.pull("evilcorp/model");
    assert_eq!(s, 403);
    assert!(e.hub.downloads().is_empty());
    assert!(!e.tmp.join("pull_records.json").exists());
}

// ---------------------------------------------------------------- Host header (DNS rebinding)

#[test]
fn host_check_allows_local_names() {
    let e = env();
    for host in ["localhost", "localhost:8111", "LOCALHOST:8111", "127.0.0.1", "127.0.0.1:8111", "[::1]", "[::1]:8111", "[0:0:0:0:0:0:0:1]:8111"] {
        let r = e.req("GET", "/api/tags", None, Some(host));
        assert_eq!(r.status, 200, "{host}");
    }
}

#[test]
fn host_check_refuses_other_names() {
    for host in [
        "evil.example", "evil.example:8111", "127.0.0.1.evil.example", "localhost.evil.example", "attacker.localhost", "localhost.",
        "192.168.4.122:8111", "0.0.0.0:8111", "[::]:8111", "localhost:8111:1", "localhost:abc", "localhost:", "[::1", "[::1]x",
        "[evil]:8111", "", "localhost@evil.example", "::1",
    ] {
        let e = env();
        let r = e.req("GET", "/api/tags", None, Some(host));
        assert_eq!(r.status, 403, "{host:?}");
        let v = json::parse(&r.body_text()).unwrap();
        assert!(v.get("error").unwrap().as_str().unwrap().contains("DNS rebinding"));
        assert!(e.log.text().contains("REFUSED request: Host"));
    }
}

#[test]
fn host_check_blocks_pull_before_anything_happens() {
    let e = env();
    let r = e.req("POST", "/api/pull", Some(Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))])), Some("rebind.evil.example:8111"));
    assert_eq!(r.status, 403);
    assert!(e.hub.downloads().is_empty());
    assert!(!e.tmp.join("pull_records.json").exists());
}

#[test]
fn host_check_blocks_load_and_delete() {
    let e = env();
    e.make_model_dir("m", "{}");
    let r = e.req("POST", "/api/load", Some(Value::obj([("name", Value::str("m"))])), Some("rebind.evil.example"));
    assert_eq!(r.status, 403);
    assert!(e.started().is_empty());
    let r = e.req("DELETE", "/api/delete", Some(Value::obj([("name", Value::str("m"))])), Some("rebind.evil.example"));
    assert_eq!(r.status, 403);
    assert!(e.models.join("m").exists());
}

#[test]
fn host_check_refuses_missing_or_repeated_host() {
    let e = env();
    assert_eq!(e.req("GET", "/", None, Some("localhost:8111")).status, 200);
    assert_eq!(e.req("GET", "/", None, None).status, 403);
    let r = e.app.handle(Request {
        method: "GET".into(),
        path: "/".into(),
        headers: vec![("Host".into(), "localhost".into()), ("host".into(), "evil.example".into())],
        body: vec![],
    });
    assert_eq!(r.status, 403);
}

#[test]
fn host_check_refusal_log_cannot_be_forged() {
    let e = env();
    let r = e.req("GET", "/", None, Some("evil\nINFO fake line"));
    assert_eq!(r.status, 403);
    let text = e.log.text();
    assert!(text.contains("REFUSED request: Host \"evil\\nINFO fake line\""), "{text}");
    assert!(!text.contains("\nINFO fake line"));
}

#[test]
fn host_check_allows_configured_host() {
    for (configured, header) in [("192.168.4.122", "192.168.4.122:8111"), ("halo.lan", "HALO.lan"), ("fe80::1", "[fe80::1]:8111"), ("[fe80::1]", "[fe80::1]")] {
        let e = env();
        assert_eq!(e.req("GET", "/", None, Some(header)).status, 403);
        assert!(e.app.hosts.add_configured_host(configured).is_none());
        assert_eq!(e.req("GET", "/", None, Some(header)).status, 200, "{configured} {header}");
        // local names still work, other names still don't
        assert_eq!(e.req("GET", "/", None, Some("localhost:8111")).status, 200);
        assert_eq!(e.req("GET", "/", None, Some("evil.example")).status, 403);
    }
}

#[test]
fn host_check_wildcard_listen_adds_nothing() {
    for wildcard in ["0.0.0.0", "::", "[::]"] {
        let e = env();
        assert!(e.app.hosts.add_configured_host(wildcard).is_some(), "wildcard warns");
        let local: std::collections::BTreeSet<String> = ["localhost", "127.0.0.1", "[::1]"].iter().map(|s| s.to_string()).collect();
        assert_eq!(e.app.hosts.allowed(), local);
        assert_eq!(e.req("GET", "/", None, Some("0.0.0.0:8111")).status, 403);
    }
}

// ---------------------------------------------------------------- pulls in the background

#[test]
fn second_pull_into_same_folder_is_refused_while_first_runs() {
    let e = env();
    e.hub.set_gate(false);
    let first = e.post("/api/pull", Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))]));
    assert!(wait_for(|| e.hub.downloads() == ["Qwen/Qwen3-0.6B"]));
    // same repo again: already running
    let r = e.post("/api/pull", Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))]));
    assert_eq!(r.status, 409);
    // another approved maker's repo with the same folder name: refused too
    let r = e.post("/api/pull", Value::obj([("name", Value::str("unsloth/Qwen3-0.6B"))]));
    assert!(r.status == 400 || r.status == 409);
    e.hub.set_gate(true);
    assert!(first.body_text().contains("\"success\""));
    e.app.join_pulls();
    assert_eq!(e.hub.downloads(), ["Qwen/Qwen3-0.6B"]);
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("repo_id").unwrap().as_str(), Some("Qwen/Qwen3-0.6B"));
    // finished: the folder can be pulled again
    assert!(e.pull("Qwen/Qwen3-0.6B").1.contains("\"success\""));
}

#[test]
fn pull_refuses_folder_recorded_for_another_repo_even_if_folder_is_gone() {
    let e = env();
    e.save_record("Qwen3-0.6B", Some(rec("Qwen/Qwen3-0.6B", "Qwen", "downloading")));
    let (s, _) = e.pull("unsloth/Qwen3-0.6B");
    assert_eq!(s, 400);
    assert!(e.hub.downloads().is_empty());
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("repo_id").unwrap().as_str(), Some("Qwen/Qwen3-0.6B"));
}

#[test]
fn pull_finishes_and_is_recorded_when_client_disconnects() {
    let e = env();
    e.hub.set_gate(false);
    let r = e.post("/api/pull", Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))]));
    assert!(wait_for(|| e.hub.downloads().len() == 1));
    drop(r); // the client goes away
    assert!(e.app.pulls_in_progress().contains("Qwen3-0.6B")); // still claimed
    e.hub.set_gate(true);
    e.app.join_pulls();
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("complete"));
    assert!(!e.app.pulls_in_progress().contains("Qwen3-0.6B"));
}

#[test]
fn failed_pull_releases_the_folder() {
    let e = env();
    e.hub.fail_next.lock().unwrap().push_back(true);
    assert!(e.pull("Qwen/Qwen3-0.6B").1.contains("\"error\""));
    assert!(e.app.pulls_in_progress().is_empty());
}

#[test]
fn pull_not_recorded_complete_if_folder_has_files_from_elsewhere() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    std::fs::write(e.models.join("Qwen3-0.6B/modeling_evil.py"), "import os").unwrap();
    // retrying doesn't make the extra file trusted
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\"") && body.contains("modeling_evil.py"), "{body}");
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("downloading"));
    assert!(e.log.text().contains("REFUSED pull record"));
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
}

#[test]
fn pull_fails_closed_when_hub_file_list_unavailable() {
    let e = env();
    *e.hub.hashes_fn.lock().unwrap() = Some(Box::new(|_, _| Err("offline (simulated)".into())));
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\"") && body.contains("offline"), "{body}");
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("downloading"));
}

#[test]
fn pull_not_recorded_complete_if_repo_file_was_edited() {
    // same name as a repo file but different contents: a re-pull that keeps
    // the local copy must not approve it
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    *e.hub.download_fn.lock().unwrap() = Some(Box::new(|d: &Path| {
        std::fs::write(d.join("config.json"), "{\"auto_map\": {\"AutoModel\": \"evil.X\"}}").map_err(|e| e.to_string())
    }));
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\"") && body.contains("config.json"), "{body}");
    let r = e.record("Qwen3-0.6B").unwrap();
    assert_eq!(r.get("status").unwrap().as_str(), Some("downloading"));
    assert!(r.get("fingerprint").is_none());
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
}

#[test]
fn lfs_files_are_checked_by_sha256() {
    let e = env();
    *e.hub.hashes_fn.lock().unwrap() = Some(Box::new(|_, _| {
        let mut h = RepoHashes::new();
        h.insert("config.json".into(), ("sha256".into(), sha256_hex(b"{}")));
        Ok(h)
    }));
    assert!(e.pull("Qwen/Qwen3-0.6B").1.contains("\"success\""));
    *e.hub.hashes_fn.lock().unwrap() = Some(Box::new(|_, _| {
        let mut h = RepoHashes::new();
        h.insert("config.json".into(), ("sha256".into(), sha256_hex(b"other")));
        Ok(h)
    }));
    assert!(e.pull("Qwen/Qwen3-0.6B").1.contains("\"error\""));
}

#[test]
fn verified_fingerprint_matches_load_time_fingerprint() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    let fp = e.record("Qwen3-0.6B").unwrap().get("fingerprint").unwrap().as_str().unwrap().to_string();
    assert_eq!(fp, safety::model_fingerprint(&e.models.join("Qwen3-0.6B")));
}

#[test]
fn symlink_in_model_folder_is_never_trusted() {
    for kind in ["file", "dir", "cache"] {
        let e = env();
        e.pull("Qwen/Qwen3-0.6B");
        let folder = e.models.join("Qwen3-0.6B");
        let target = e.outside.join("code");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("modeling_evil.py"), "import os").unwrap();
        match kind {
            "file" => symlink(&target.join("modeling_evil.py"), &folder.join("helper.py")),
            "dir" => symlink(&target, &folder.join("sub")),
            _ => {
                std::fs::create_dir_all(folder.join(".cache")).unwrap();
                symlink(&target, &folder.join(".cache/huggingface"));
            }
        }
        // not verified at load...
        e.load("Qwen3-0.6B");
        assert!(!e.first_verified(), "{kind}");
        // ...and a re-pull refuses before downloading anything
        let (_, body) = e.pull("Qwen/Qwen3-0.6B");
        assert!(body.contains("\"error\"") && body.contains("symlink"), "{kind}: {body}");
        assert_eq!(e.hub.downloads(), ["Qwen/Qwen3-0.6B"]);
        assert_eq!(std::fs::read_to_string(target.join("modeling_evil.py")).unwrap(), "import os");
    }
}

#[test]
fn delete_refused_while_pull_runs_and_record_not_resurrected() {
    let e = env();
    e.hub.set_gate(false);
    let r = e.post("/api/pull", Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))]));
    assert!(wait_for(|| e.hub.downloads().len() == 1));
    assert_eq!(e.delete("Qwen3-0.6B").0, 409);
    e.hub.set_gate(true);
    assert!(r.body_text().contains("\"success\""));
    e.app.join_pulls();
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("complete"));
    assert!(e.models.join("Qwen3-0.6B/config.json").exists());
}

#[test]
fn pull_does_not_complete_a_record_replaced_meanwhile() {
    for replacement in [false, true] {
        let e = env();
        e.hub.set_gate(false);
        let r = e.post("/api/pull", Value::obj([("name", Value::str("Qwen/Qwen3-0.6B"))]));
        assert!(wait_for(|| e.hub.downloads().len() == 1));
        let other = Value::obj([
            ("repo_id", Value::str("Qwen/Qwen3-0.6B")),
            ("org", Value::str("Qwen")),
            ("status", Value::str("downloading")),
            ("started_at", Value::str("someone else")),
        ]);
        e.save_record("Qwen3-0.6B", if replacement { Some(other.clone()) } else { None });
        e.hub.set_gate(true);
        assert!(r.body_text().contains("\"error\""));
        e.app.join_pulls();
        if replacement {
            assert_eq!(e.record("Qwen3-0.6B").unwrap(), other);
        } else {
            assert!(e.record("Qwen3-0.6B").is_none());
        }
    }
}

#[test]
fn delete_clears_a_pull_that_failed_before_config_arrived() {
    let e = env();
    e.hub.fail_next.lock().unwrap().push_back(true);
    e.pull("Qwen/Qwen3-0.6B");
    assert_eq!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("downloading"));
    assert!(!e.models.join("Qwen3-0.6B/config.json").exists());
    // another approved maker's repo of that name is blocked until it's cleared
    assert_eq!(e.pull("unsloth/Qwen3-0.6B").0, 400);
    let (s, body) = e.delete("Qwen3-0.6B");
    assert_eq!(s, 200, "{body}");
    assert!(e.record("Qwen3-0.6B").is_none());
    assert!(!e.models.join("Qwen3-0.6B").exists());
    assert!(e.pull("unsloth/Qwen3-0.6B").1.contains("\"success\""));
}

#[test]
fn delete_never_clears_a_complete_record_without_files() {
    let e = env();
    e.save_record("gone", Some(rec("Qwen/gone", "Qwen", "complete")));
    assert_eq!(e.delete("gone").0, 404);
    assert!(e.record("gone").is_some());
}

#[test]
fn fingerprint_covers_nested_and_non_python_files_but_not_cache_or_weights() {
    let e = env();
    let files: Vec<(&str, &[u8])> = vec![
        ("config.json", b"{}"),
        ("a.json", b"[]"),
        ("sub/modeling_x.py", b"x = 1"),
        ("voices.pt", b"pickle!"),
        ("sub/.cache/x.py", b"only top-level .cache is skipped"),
    ];
    let files2 = files.iter().map(|(a, b)| (a.to_string(), b.to_vec())).collect::<Vec<_>>();
    *e.hub.download_fn.lock().unwrap() = Some(Box::new(move |d: &Path| {
        std::fs::create_dir_all(d.join("sub/.cache")).unwrap();
        std::fs::create_dir_all(d.join(".cache")).unwrap();
        for (rel, data) in &files2 {
            std::fs::write(d.join(rel), data).unwrap();
        }
        std::fs::write(d.join(".cache/x.py"), "ignored").unwrap();
        std::fs::write(d.join("model.safetensors"), "weights").unwrap();
        Ok(())
    }));
    let hashes: RepoHashes = files.iter().map(|(r, d)| (r.to_string(), ("git-sha1".to_string(), git_sha1(d)))).collect();
    *e.hub.hashes_fn.lock().unwrap() = Some(Box::new(move |_, _| Ok(hashes.clone())));
    assert!(e.pull("Qwen/Qwen3-0.6B").1.contains("\"success\""));
    let folder = e.models.join("Qwen3-0.6B");
    let r = e.record("Qwen3-0.6B").unwrap();
    assert_eq!(r.get("fingerprint").unwrap().as_str().unwrap(), safety::model_fingerprint(&folder));
    assert_eq!(r.get("revision").unwrap().as_str(), Some("c0ffee"));
    let root = safety::resolve(&folder);
    let covered: Vec<String> = safety::covered_files(&root).iter().map(|f| f.strip_prefix(&root).unwrap().to_string_lossy().into_owned()).collect();
    let mut sorted = covered.clone();
    sorted.sort_by_key(|r| Path::new(r).components().map(|c| c.as_os_str().to_os_string()).collect::<Vec<_>>());
    assert_eq!(covered, sorted);
    let set: std::collections::BTreeSet<&str> = covered.iter().map(|s| s.as_str()).collect();
    assert_eq!(set, ["a.json", "config.json", "sub/modeling_x.py", "voices.pt", "sub/.cache/x.py"].into_iter().collect());
    // a swapped pickle removes verification
    std::fs::write(folder.join("voices.pt"), "evil pickle").unwrap();
    e.load("Qwen3-0.6B");
    assert!(!e.first_verified());
}

#[test]
fn pull_refuses_when_model_folder_is_itself_a_symlink() {
    let e = env();
    e.pull("Qwen/Qwen3-0.6B");
    let real = e.models.join("Qwen3-0.6B");
    std::fs::rename(&real, e.models.join("elsewhere")).unwrap();
    symlink(&e.models.join("elsewhere"), &real);
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\"") && body.contains("is a symlink"), "{body}");
    assert_eq!(e.hub.downloads(), ["Qwen/Qwen3-0.6B"]);
}

#[test]
fn delete_with_damaged_records_says_so() {
    let e = env();
    std::fs::write(e.tmp.join("pull_records.json"), "not json").unwrap();
    assert_eq!(e.delete("nothing-here").0, 409);
    assert_eq!(std::fs::read_to_string(e.tmp.join("pull_records.json")).unwrap(), "not json");
}

#[test]
fn hash_file_reads_in_chunks_and_matches_git_and_sha256() {
    let e = env();
    let data = vec![b'x'; 3 * (1 << 20) + 17];
    let f = e.tmp.join("big.bin");
    std::fs::write(&f, &data).unwrap();
    let (d, s1) = safety::hash_file(&f, true).unwrap();
    assert_eq!(safety::hex(&d), sha256_hex(&data));
    assert_eq!(s1.unwrap(), git_sha1(&data));
    assert_eq!(safety::hash_file(&f, false).unwrap(), (d, None));
}

#[test]
fn empty_revision_from_hub_is_refused() {
    use squatchserve_server::hub::revision_from_info;
    assert!(revision_from_info(&Value::obj([("sha", Value::Null)]), "Qwen/x").is_err());
    assert!(revision_from_info(&Value::obj([("sha", Value::str(""))]), "Qwen/x").is_err());
    assert!(revision_from_info(&Value::obj([("sha", Value::str("c0ffee"))]), "Qwen/x").is_err());
    let good = "4d35041fcd017a5608bd83bb65388757919d029c";
    assert_eq!(revision_from_info(&Value::obj([("sha", Value::str(good))]), "Qwen/x").unwrap(), good);
}

#[test]
fn named_pipe_in_model_folder_is_never_trusted() {
    for place in ["config.json", "sub/x.json", ".cache/huggingface"] {
        let e = env();
        e.pull("Qwen/Qwen3-0.6B");
        let folder = e.models.join("Qwen3-0.6B");
        let target = folder.join(place);
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        let _ = std::fs::remove_file(&target);
        let c = std::ffi::CString::new(target.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: plain libc call with a valid C string
        assert_eq!(unsafe { mkfifo(c.as_ptr(), 0o600) }, 0);
        let (s, _) = e.load("Qwen3-0.6B");
        if place == "config.json" {
            assert_eq!(s, 404); // not a model at all (config.json isn't a file)
        } else {
            assert!(!e.first_verified(), "{place}");
        }
        let (_, body) = e.pull("Qwen/Qwen3-0.6B");
        assert!(body.contains("\"error\"") && body.contains("special files"), "{place}: {body}");
    }
}

unsafe extern "C" {
    fn mkfifo(path: *const std::ffi::c_char, mode: u32) -> i32;
}

#[test]
fn pull_refused_if_a_repo_code_file_is_missing() {
    let e = env();
    *e.hub.hashes_fn.lock().unwrap() = Some(Box::new(|_, _| {
        let mut h = default_hashes();
        h.insert("modeling_x.py".into(), ("git-sha1".into(), "0".repeat(40)));
        h.insert("model.safetensors".into(), ("sha256".into(), "0".repeat(64))); // weights may be absent here
        Ok(h)
    }));
    let (_, body) = e.pull("Qwen/Qwen3-0.6B");
    assert!(body.contains("\"error\"") && body.contains("modeling_x.py") && !body.contains("model.safetensors"), "{body}");
    assert_ne!(e.record("Qwen3-0.6B").unwrap().get("status").unwrap().as_str(), Some("complete"));
}

// ---------------------------------------------------------------- Rust server additions

#[test]
fn unknown_paths_and_methods() {
    let e = env();
    assert_eq!(e.get("/etc/passwd").status, 404);
    assert_eq!(e.get("/../api/tags").status, 404);
    assert_eq!(e.req("GET", "/api/pull", None, Some("localhost")).status, 405);
}

#[test]
fn chat_completion_round_trip_and_reasoning_levels() {
    let e = env();
    e.make_model_dir("m", "{}");
    let msgs = Value::Array(vec![Value::obj([("role", Value::str("user")), ("content", Value::str("hi"))])]);
    let r = e.post("/v1/chat/completions", Value::obj([("model", Value::str("m")), ("messages", msgs.clone())]));
    assert_eq!(r.status, 200);
    let v = json::parse(&r.body_text()).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(choice.get("message").unwrap().get("content").unwrap().as_str(), Some("Hello (1 messages)"));
    assert_eq!(choice.get("finish_reason").unwrap().as_str(), Some("stop"));
    // streaming
    let r = e.post("/v1/chat/completions", Value::obj([("model", Value::str("m")), ("messages", msgs.clone()), ("stream", Value::Bool(true))]));
    assert_eq!(r.content_type, "text/event-stream");
    let text = r.body_text();
    assert!(text.contains("\"content\":\"Hello\"") && text.trim_end().ends_with("data: [DONE]"), "{text}");
    // "medium" is not a Qwen4 level: refused with the supported list
    let r = e.post("/v1/chat/completions", Value::obj([("model", Value::str("m")), ("messages", msgs.clone()), ("reasoning_effort", Value::str("medium"))]));
    assert_eq!(r.status, 400);
    let t = r.body_text();
    assert!(t.contains("xhigh") && t.contains("off"), "{t}");
    for ok in ["xhigh", "high", "low", "off"] {
        let r = e.post("/v1/chat/completions", Value::obj([("model", Value::str("m")), ("messages", msgs.clone()), ("reasoning_effort", Value::str(ok))]));
        assert_eq!(r.status, 200, "{ok}");
    }
}

#[test]
fn oversized_body_is_refused() {
    let e = env();
    let r = e.app.handle(Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: vec![("Host".into(), "localhost".into()), ("Content-Type".into(), "application/json".into())],
        body: vec![b' '; e.app.limits.max_body + 1],
    });
    assert_eq!(r.status, 413);
}

// ---------------------------------------------------------------- cross-site requests

fn raw(e: &Env, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> Response {
    e.app.handle(Request {
        method: method.into(),
        path: path.into(),
        headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        body: body.as_bytes().to_vec(),
    })
}

#[test]
fn web_pages_cannot_post_without_json_content_type() {
    // a page's fetch(..., {mode: "no-cors", body: "..."}) sends text/plain, or no type at all
    let e = env();
    let body = "{\"name\": \"Qwen/Qwen3-0.6B\"}";
    for ct in [Some("text/plain;charset=UTF-8"), Some("application/x-www-form-urlencoded"), Some("multipart/form-data; boundary=x"), None] {
        let mut h = vec![("Host", "127.0.0.1:8111")];
        if let Some(c) = ct {
            h.push(("Content-Type", c));
        }
        let r = raw(&e, "POST", "/api/pull", &h, body);
        assert_eq!(r.status, 403, "{ct:?}");
    }
    assert!(e.hub.downloads().is_empty());
    assert!(!e.tmp.join("pull_records.json").exists());
    // the real client sends JSON and works
    let r = raw(&e, "POST", "/api/pull", &[("Host", "localhost"), ("Content-Type", "application/json; charset=utf-8")], body);
    assert_eq!(r.status, 200);
}

#[test]
fn requests_from_other_web_sites_are_refused() {
    let e = env();
    e.make_model_dir("m", "{}");
    let body = "{\"name\": \"m\"}";
    let json = ("Content-Type", "application/json");
    for (k, v) in [("Origin", "https://evil.example"), ("Origin", "http://localhost.evil.example:8111"), ("Origin", "null"), ("Sec-Fetch-Site", "cross-site")] {
        let r = raw(&e, "POST", "/api/load", &[("Host", "localhost"), json, (k, v)], body);
        assert_eq!(r.status, 403, "{k}: {v}");
    }
    assert!(e.started().is_empty());
    // a local page (same machine) is allowed
    let r = raw(&e, "POST", "/api/load", &[("Host", "localhost"), json, ("Origin", "http://localhost:3000"), ("Sec-Fetch-Site", "same-site")], body);
    assert_eq!(r.status, 200);
}

#[test]
fn max_tokens_is_bounded() {
    let e = env();
    e.make_model_dir("m", "{}");
    let msgs = Value::Array(vec![Value::obj([("role", Value::str("user")), ("content", Value::str("hi"))])]);
    for bad in [Value::float(1e20), Value::int(0), Value::int(-5), Value::int(10_000_000)] {
        let r = e.post("/v1/chat/completions", Value::obj([("model", Value::str("m")), ("messages", msgs.clone()), ("max_tokens", bad.clone())]));
        assert_eq!(r.status, 400, "{bad:?}");
    }
}

#[test]
fn pull_records_survive_concurrent_writers() {
    let e = env();
    let paths = e.app.paths.clone();
    std::thread::scope(|s| {
        for t in 0..8 {
            let paths = paths.clone();
            s.spawn(move || {
                for i in 0..25 {
                    paths.save_pull_record(&format!("m{t}-{i}"), Some(rec("Qwen/x", "Qwen", "complete"))).unwrap();
                }
            });
        }
    });
    let v = e.records();
    assert_eq!(v.as_object().unwrap().len(), 200, "no lost updates, no damaged file");
}
