//! Keeping SquatchServe inside its models folder, and knowing where each
//! model came from. Port of the security fixes in the Python server
//! (security-fixes branch), with the same rules and file formats, so the
//! Python and Rust servers can share approved_orgs.json and
//! pull_records.json.
//!
//! - Model names are single plain names: letters, digits, '.', '_', '-', '+'.
//!   No paths, no "..", nothing that resolves outside the models folder.
//! - Downloads come only from Hugging Face orgs listed in approved_orgs.json
//!   (re-read on every use; unreadable = nothing approved).
//! - pull_records.json (kept outside the model folders, so a model can't
//!   vouch for itself) records which repo each folder came from, at which
//!   commit, and a fingerprint of every file that isn't inert weights.
//!   A damaged records file stops pulls and deletes until fixed, and is never
//!   overwritten.
//!
//! The Rust engine never runs code from a model folder (no
//! trust_remote_code: the tokenizer and chat format are built in). The
//! "verified" status below is still computed and reported, so a tampered
//! config or tokenizer file is visible, and so the records stay compatible
//! with the Python server, which does use them to gate remote code.

use crate::log::Log;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use squatchserve_core::json::{self, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::os::unix::fs::FileTypeExt;
use std::path::{Component, Path, PathBuf};

/// Weight formats that can't run code when loaded; every other file in a
/// model folder is fingerprinted.
pub const INERT_WEIGHT_SUFFIXES: [&str; 2] = [".safetensors", ".gguf"];

#[derive(Debug, Clone)]
pub struct Paths {
    pub models_dir: PathBuf,
    pub approved_orgs_file: PathBuf,
    pub pull_records_file: PathBuf,
}

/// Why something was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// Unsafe name or location (HTTP 400).
    Unsafe(String),
    /// Org not on the approved list (HTTP 403).
    NotApproved(String),
    /// pull_records.json exists but can't be read (HTTP 409).
    RecordsUnreadable(String),
    /// No such model (HTTP 404).
    NotFound(String),
}

impl Refusal {
    pub fn message(&self) -> &str {
        match self {
            Refusal::Unsafe(m) | Refusal::NotApproved(m) | Refusal::RecordsUnreadable(m) | Refusal::NotFound(m) => m,
        }
    }
    pub fn status(&self) -> u16 {
        match self {
            Refusal::Unsafe(_) => 400,
            Refusal::NotApproved(_) => 403,
            Refusal::RecordsUnreadable(_) => 409,
            Refusal::NotFound(_) => 404,
        }
    }
}

/// One lock for every read-modify-write of pull_records.json: pulls,
/// deletes and completions run on different threads.
static RECORDS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn records_lock() -> std::sync::MutexGuard<'static, ()> {
    RECORDS_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

// ---------------------------------------------------------------- names

fn name_char(c: char, first: bool) -> bool {
    c.is_ascii_alphanumeric() || (!first && matches!(c, '.' | '_' | '-' | '+'))
}

/// Why a model name is unsafe, or None if it is one plain name.
pub fn model_name_problem(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        return Some("the model name is empty");
    }
    if name.contains('\0') {
        return Some("the model name contains a null byte");
    }
    if name.starts_with('/') || name.starts_with('~') {
        return Some("absolute paths are not allowed; give just the model's name");
    }
    if name.contains("..") {
        return Some("names containing '..' are not allowed");
    }
    if name.contains('/') || name.contains('\\') {
        return Some("the name must be a single model name, not a path");
    }
    let mut chars = name.chars();
    let ok = chars.next().is_some_and(|c| name_char(c, true)) && chars.all(|c| name_char(c, false));
    if !ok {
        return Some("the name may only contain letters, numbers, '.', '_', '-' and '+'");
    }
    None
}

fn repo_part_ok(s: &str) -> bool {
    let mut cs = s.chars();
    cs.next().is_some_and(|c| c.is_ascii_alphanumeric()) && cs.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// "org/name" -> (org, name) if it is a plain Hugging Face repo id.
pub fn parse_repo_id(id: &str) -> Option<(&str, &str)> {
    if id.contains("..") {
        return None;
    }
    let (org, name) = id.split_once('/')?;
    if repo_part_ok(org) && repo_part_ok(name) { Some((org, name)) } else { None }
}

// ---------------------------------------------------------------- paths

/// Resolve symlinks and ".." like Python's `Path.resolve()` (non-strict:
/// parts that don't exist are kept as they are).
pub fn resolve(path: &Path) -> PathBuf {
    let start: PathBuf = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(path) };
    let mut todo: Vec<OsString> = start.components().rev().filter_map(|c| match c {
        Component::Normal(s) => Some(s.to_os_string()),
        Component::ParentDir => Some(OsString::from("..")),
        _ => None,
    }).collect();
    let mut out = PathBuf::from("/");
    let mut links = 0;
    while let Some(c) = todo.pop() {
        if c == ".." {
            out.pop();
            continue;
        }
        if c == "." {
            continue;
        }
        let candidate = out.join(&c);
        match fs::symlink_metadata(&candidate) {
            Ok(m) if m.file_type().is_symlink() && links < 40 => {
                links += 1;
                match fs::read_link(&candidate) {
                    Ok(target) => {
                        if target.is_absolute() {
                            out = PathBuf::from("/");
                        }
                        for tc in target.components().rev() {
                            match tc {
                                Component::Normal(s) => todo.push(s.to_os_string()),
                                Component::ParentDir => todo.push(OsString::from("..")),
                                _ => {}
                            }
                        }
                    }
                    Err(_) => out = candidate,
                }
            }
            _ => out = candidate,
        }
    }
    out
}

impl Paths {
    fn root(&self) -> PathBuf {
        resolve(&self.models_dir)
    }

    /// True if `path`, fully resolved, is an entry directly inside the models
    /// folder (and not the folder itself).
    pub fn is_direct_child(&self, path: &Path) -> bool {
        let root = self.root();
        let real = resolve(path);
        real != root && real.parent() == Some(root.as_path())
    }

    fn refuse(&self, log: &Log, action: &str, name: &str, reason: &str) -> Refusal {
        log.warn(&format!("REFUSED {action}: name={name:?} - {reason}"));
        Refusal::Unsafe(format!("Refused {action} of {name:?}: {reason}."))
    }

    /// Validate a model name and return models_dir/name (not resolved).
    pub fn safe_model_path(&self, log: &Log, name: &str, action: &str) -> Result<PathBuf, Refusal> {
        if let Some(p) = model_name_problem(name) {
            return Err(self.refuse(log, action, name, &format!("{p} (models must be inside {})", self.models_dir.display())));
        }
        let candidate = self.models_dir.join(name);
        if !self.is_direct_child(&candidate) {
            return Err(self.refuse(
                log,
                action,
                name,
                &format!("it resolves to a location outside the models folder {} (symlink?)", self.models_dir.display()),
            ));
        }
        Ok(candidate)
    }

    /// Find a model: a folder with config.json, or a .gguf file. Returns the
    /// unresolved path and whether it is GGUF.
    pub fn locate_model(&self, log: &Log, name: &str, action: &str) -> Result<(PathBuf, bool), Refusal> {
        let dir = self.safe_model_path(log, name, action)?;
        if dir.is_dir() && dir.join("config.json").is_file() {
            return Ok((dir, false));
        }
        let gguf = self.safe_model_path(log, &format!("{name}.gguf"), action)?;
        if gguf.is_file() {
            return Ok((gguf, true));
        }
        if name.ends_with(".gguf") && dir.is_file() {
            return Ok((dir, true));
        }
        Err(Refusal::NotFound(format!("Model not found: {name}")))
    }

    /// The models in the folder (skipping anything that isn't a plain name
    /// or that links outside it).
    pub fn available_models(&self) -> Vec<(String, PathBuf, &'static str, u64, std::time::SystemTime)> {
        let mut out = Vec::new();
        let Ok(rd) = fs::read_dir(&self.models_dir) else { return out };
        for e in rd.flatten() {
            let path = e.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else { continue };
            if model_name_problem(&name).is_some() || !self.is_direct_child(&path) {
                continue;
            }
            let mtime = fs::metadata(&path).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
            if path.is_dir() {
                if path.join("config.json").exists() {
                    out.push((name, path.clone(), "safetensors", dir_size(&path), mtime));
                }
            } else if let Some(stem) = name.strip_suffix(".gguf") {
                let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                out.push((stem.to_string(), path, "gguf", size, mtime));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    // ------------------------------------------------------------ approved orgs

    /// approved_orgs.json, re-read every time. Unreadable = nothing approved.
    pub fn load_approved_orgs(&self, log: &Log) -> BTreeSet<String> {
        let read = || -> Result<BTreeSet<String>, String> {
            let text = fs::read_to_string(&self.approved_orgs_file).map_err(|e| e.to_string())?;
            let v = json::parse(&text).map_err(|e| e.to_string())?;
            let list = v.get("approved_orgs").and_then(Value::as_array).cloned().unwrap_or_default();
            Ok(list.iter().filter_map(Value::as_str).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect())
        };
        match read() {
            Ok(s) => s,
            Err(e) => {
                log.error(&format!(
                    "Could not read approved orgs list {}: {e} - treating every org as NOT approved",
                    self.approved_orgs_file.display()
                ));
                BTreeSet::new()
            }
        }
    }

    pub fn is_org_approved(&self, log: &Log, org: &str) -> bool {
        !org.is_empty() && self.load_approved_orgs(log).contains(&org.to_lowercase())
    }

    // ------------------------------------------------------------ pull records

    /// pull_records.json: {folder: {repo_id, org, status, fingerprint, ...}}.
    /// Missing file = no records; damaged = an error that stops pulls/deletes.
    pub fn read_pull_records(&self) -> Result<Vec<(String, Value)>, Refusal> {
        if !self.pull_records_file.exists() && fs::symlink_metadata(&self.pull_records_file).is_err() {
            return Ok(Vec::new());
        }
        let damaged = |e: String| {
            Refusal::RecordsUnreadable(format!(
                "{} can't be read ({e}). Fix or move it aside, then retry. Until then every model counts as unverified.",
                self.pull_records_file.display()
            ))
        };
        let text = fs::read_to_string(&self.pull_records_file).map_err(|e| damaged(e.to_string()))?;
        match json::parse(&text) {
            Ok(Value::Object(items)) => Ok(items),
            Ok(_) => Err(damaged("top level is not a JSON object".into())),
            Err(e) => Err(damaged(e.to_string())),
        }
    }

    /// Records for trust decisions: a damaged file means nothing is trusted.
    pub fn load_pull_records(&self, log: &Log) -> Vec<(String, Value)> {
        match self.read_pull_records() {
            Ok(r) => r,
            Err(e) => {
                log.error(e.message());
                Vec::new()
            }
        }
    }

    pub fn pull_record(&self, log: &Log, folder: &str) -> Option<Value> {
        self.load_pull_records(log).into_iter().find(|(k, _)| k == folder).map(|(_, v)| v)
    }

    /// Add, replace or (None) remove one folder's record. Never overwrites a
    /// damaged file. Writes a temporary file and renames it into place.
    /// Takes the records lock (see `records_lock`).
    pub fn save_pull_record(&self, folder: &str, record: Option<Value>) -> Result<(), Refusal> {
        let _g = records_lock();
        self.save_pull_record_locked(folder, record)
    }

    /// `save_pull_record` for a caller already holding `records_lock()`.
    pub fn save_pull_record_locked(&self, folder: &str, record: Option<Value>) -> Result<(), Refusal> {
        let mut records = Value::Object(self.read_pull_records()?);
        match record {
            None => {
                if records.remove(folder).is_none() {
                    return Ok(());
                }
            }
            Some(r) => records.set(folder, r),
        }
        // a fresh, unique temporary file, flushed to disk, then renamed into place
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let tmp = self.pull_records_file.with_extension(format!("json.{}.{n}.tmp", std::process::id()));
        let text = pretty(&records) + "\n";
        let write = || -> std::io::Result<()> {
            use std::io::Write;
            let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()
        };
        if let Err(e) = write() {
            let _ = fs::remove_file(&tmp);
            return Err(Refusal::RecordsUnreadable(format!("can't write {}: {e}", tmp.display())));
        }
        fs::rename(&tmp, &self.pull_records_file).map_err(|e| Refusal::RecordsUnreadable(format!("can't replace {}: {e}", self.pull_records_file.display())))?;
        Ok(())
    }

    /// Which approved org a local folder came from: only SquatchServe's own
    /// finished pull record counts, and only while the folder's code/config
    /// files are unchanged since. Returns (org, reason).
    pub fn detect_model_org(&self, log: &Log, model_path: &Path) -> (Option<String>, &'static str) {
        let real = resolve(model_path);
        let Some(folder) = real.file_name().and_then(|n| n.to_str()) else { return (None, "no finished pull record") };
        let Some(record) = self.pull_record(log, folder) else { return (None, "no finished pull record") };
        if record.get("status").and_then(Value::as_str) != Some("complete") {
            return (None, "no finished pull record");
        }
        let org = record.get("org").and_then(Value::as_str);
        let repo = record.get("repo_id").and_then(Value::as_str);
        let (Some(org), Some(repo)) = (org, repo) else { return (None, "pull record is malformed") };
        if repo.split('/').next() != Some(org) {
            return (None, "pull record is malformed");
        }
        if let Some(expected) = record.get("fingerprint") {
            if expected.as_str() != Some(model_fingerprint(&real).as_str()) {
                return (None, "model's code/config files changed since it was pulled");
            }
        }
        (Some(org.to_string()), "SquatchServe pull record")
    }

    /// A model is "verified" when it is not GGUF and a finished pull record
    /// from an approved org matches its files. Returns (verified, org).
    pub fn decide_verified(&self, log: &Log, name: &str, path: &Path, is_gguf: bool) -> (bool, Option<String>) {
        if is_gguf {
            return (false, None);
        }
        let (org, source) = self.detect_model_org(log, path);
        match org {
            Some(o) if self.is_org_approved(log, &o) => (true, Some(o)),
            Some(o) => {
                log.info(&format!("Model {name:?} not verified: org {o:?} is not approved"));
                (false, Some(o))
            }
            None => {
                log.info(&format!("Model {name:?} not verified: org could not be confirmed ({source})"));
                (false, None)
            }
        }
    }

    /// Check a pull request. Returns (org, local folder).
    pub fn check_pull_allowed(&self, log: &Log, model_id: &str) -> Result<(String, PathBuf), Refusal> {
        let Some((org, repo)) = parse_repo_id(model_id) else {
            return Err(self.refuse(log, "pull", model_id, "it must be a Hugging Face id like 'Qwen/Qwen3-8B'"));
        };
        if !self.is_org_approved(log, org) {
            log.warn(&format!("REFUSED pull: {model_id:?} - org {org:?} is not approved"));
            return Err(Refusal::NotApproved(format!(
                "Refused to download {model_id}: the org '{org}' is not on the approved list. Approved makers are listed in {}; add '{org}' there if you trust it.",
                self.approved_orgs_file.display()
            )));
        }
        let local = self.safe_model_path(log, repo, "pull")?;
        let records = self.read_pull_records()?;
        let record = records.iter().find(|(k, _)| k == repo).map(|(_, v)| v.clone());
        let same_repo = record
            .as_ref()
            .and_then(|r| r.get("repo_id"))
            .and_then(Value::as_str)
            .is_some_and(|r| r.to_lowercase() == model_id.to_lowercase());
        if let Some(r) = &record {
            if !same_repo {
                let from = if r.as_object().is_some() { r.get("repo_id").map(json::to_string).unwrap_or_default() } else { "an unreadable entry".into() };
                return Err(self.refuse(
                    log,
                    "pull",
                    model_id,
                    &format!("the folder name '{repo}' is recorded as coming from {from}; delete that model first"),
                ));
            }
        }
        if (local.exists() || fs::symlink_metadata(&local).is_ok()) && !same_repo {
            return Err(self.refuse(
                log,
                "pull",
                model_id,
                &format!(
                    "a folder named '{repo}' already exists in {} and was not pulled from {model_id}; delete or rename it first",
                    self.models_dir.display()
                ),
            ));
        }
        Ok((org.to_string(), local))
    }
}

fn dir_size(p: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(e.path());
            } else if ft.is_file() {
                total += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    total
}

/// JSON with 2-space indentation, like Python's json.dumps(indent=2).
pub fn pretty(v: &Value) -> String {
    fn go(v: &Value, ind: usize, out: &mut String) {
        match v {
            Value::Object(items) if !items.is_empty() => {
                out.push_str("{\n");
                for (i, (k, val)) in items.iter().enumerate() {
                    out.push_str(&" ".repeat(ind + 2));
                    json::write_string(out, k);
                    out.push_str(": ");
                    go(val, ind + 2, out);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&" ".repeat(ind));
                out.push('}');
            }
            Value::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, val) in items.iter().enumerate() {
                    out.push_str(&" ".repeat(ind + 2));
                    go(val, ind + 2, out);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&" ".repeat(ind));
                out.push(']');
            }
            other => out.push_str(&json::dumps_python(other)),
        }
    }
    let mut s = String::new();
    go(v, 0, &mut s);
    s
}

// ---------------------------------------------------------------- fingerprints

/// Every entry inside a model folder (any depth, `.cache` included) that is
/// a symlink or anything but a plain file or folder (pipe, socket, device),
/// without following links. Relative paths, sorted.
pub fn find_symlinks(model_dir: &Path) -> Vec<String> {
    let root = resolve(model_dir);
    let mut found = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let path = e.path();
            let Ok(m) = fs::symlink_metadata(&path) else { continue };
            let ft = m.file_type();
            if ft.is_dir() {
                stack.push(path);
            } else if !ft.is_file() || ft.is_symlink() || ft.is_fifo() || ft.is_socket() || ft.is_block_device() || ft.is_char_device() {
                found.push(path.strip_prefix(&root).unwrap_or(&path).to_string_lossy().into_owned());
            }
        }
    }
    found.sort();
    found
}

/// Sort key matching Python's Path ordering (component by component).
fn path_key(p: &Path) -> Vec<OsString> {
    p.components().map(|c| c.as_os_str().to_os_string()).collect()
}

/// The files that can decide what a model does: every regular file except
/// the top-level `.cache` folder and safetensors/GGUF weights. Sorted.
pub fn covered_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let path = e.path();
            let Ok(m) = fs::symlink_metadata(&path) else { continue };
            let name = e.file_name();
            let name = name.to_string_lossy();
            if m.file_type().is_dir() {
                if d == root && name == ".cache" {
                    continue;
                }
                stack.push(path);
            } else if m.file_type().is_file() && !INERT_WEIGHT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                files.push(path);
            }
        }
    }
    files.sort_by_key(|p| path_key(p));
    files
}

/// (sha256, git blob sha1 if asked), reading in 1 MiB chunks.
pub fn hash_file(path: &Path, git_sha1: bool) -> std::io::Result<([u8; 32], Option<String>)> {
    let mut f = fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut sha256 = Sha256::new();
    let mut sha1 = if git_sha1 {
        let mut h = Sha1::new();
        h.update(format!("blob {len}\0").as_bytes());
        Some(h)
    } else {
        None
    };
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha256.update(&buf[..n]);
        if let Some(h) = sha1.as_mut() {
            h.update(&buf[..n]);
        }
    }
    Ok((sha256.finalize().into(), sha1.map(|h| hex(&h.finalize()))))
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn fingerprint_from(root: &Path, digests: &BTreeMap<Vec<OsString>, (PathBuf, [u8; 32])>) -> String {
    let mut h = Sha256::new();
    for (path, d) in digests.values() {
        let rel = path.strip_prefix(root).unwrap_or(path);
        h.update(rel.as_os_str().as_encoded_bytes());
        h.update([0u8]);
        h.update(d);
    }
    hex(&h.finalize())
}

/// Hash of the covered files. A folder containing any symlink or special
/// file gets a value no pull ever records, so it is never verified.
pub fn model_fingerprint(model_dir: &Path) -> String {
    let root = resolve(model_dir);
    let links = find_symlinks(&root);
    if !links.is_empty() {
        return format!("contains-symlinks-or-special-files:{}", links.join(","));
    }
    let mut digests = BTreeMap::new();
    for f in covered_files(&root) {
        if let Ok((d, _)) = hash_file(&f, false) {
            digests.insert(path_key(&f), (f, d));
        }
    }
    fingerprint_from(&root, &digests)
}

/// What the Hub publishes for each file of a repo: ("sha256", hex) for LFS
/// files, ("git-sha1", blob id) for the rest.
pub type RepoHashes = BTreeMap<String, (String, String)>;

/// Before a pull is recorded as complete: every covered file must be in the
/// repo with exactly the Hub's contents, every code/config file of the repo
/// must be here, and there must be no symlinks. Returns the fingerprint,
/// computed from the same bytes that were checked.
pub fn verify_against_repo_and_fingerprint(log: &Log, model_id: &str, model_dir: &Path, expected: &RepoHashes) -> Result<String, String> {
    let root = resolve(model_dir);
    let links = find_symlinks(&root);
    let folder = model_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if !links.is_empty() {
        log.warn(&format!("REFUSED pull record for {model_id:?}: symlinks/special files in the folder: {links:?}"));
        return Err(format!("{folder} contains symlinks or special files ({}). Delete the folder and pull again.", links.join(", ")));
    }
    let mut digests = BTreeMap::new();
    let mut bad: Vec<String> = Vec::new();
    let mut present = BTreeSet::new();
    for f in covered_files(&root) {
        let rel = f.strip_prefix(&root).unwrap_or(&f).to_string_lossy().into_owned();
        let (kind, want) = expected.get(&rel).cloned().unwrap_or_default();
        let (d, sha1) = hash_file(&f, kind == "git-sha1").map_err(|e| format!("can't read {rel}: {e}"))?;
        let ok = match kind.as_str() {
            "sha256" => hex(&d) == want,
            "git-sha1" => sha1.as_deref() == Some(want.as_str()),
            _ => false,
        };
        if !ok {
            bad.push(rel.clone());
        }
        present.insert(rel);
        digests.insert(path_key(&f), (f, d));
    }
    let mut missing: Vec<String> = expected
        .keys()
        .filter(|rel| !INERT_WEIGHT_SUFFIXES.iter().any(|s| rel.ends_with(s)) && !present.contains(*rel))
        .cloned()
        .collect();
    missing.sort();
    bad.extend(missing);
    if !bad.is_empty() {
        log.warn(&format!("REFUSED pull record for {model_id:?}: files not in the repo, changed or missing: {bad:?}"));
        return Err(format!(
            "{folder} has files that are not part of {model_id}, differ from it, or are missing: {}. Delete the folder and pull again.",
            bad.join(", ")
        ));
    }
    Ok(fingerprint_from(&root, &digests))
}
