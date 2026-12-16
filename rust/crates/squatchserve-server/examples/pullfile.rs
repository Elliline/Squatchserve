//! Download chosen files of an approved Hugging Face repo with SquatchServe's
//! pull checks, for repos too big to pull whole (one quant of a GGUF repo):
//!   pullfile <org/repo> <dest folder> <file in the repo>... [--list]
//!
//! As `/api/pull`: the org must be on approved_orgs.json (the server's
//! config folder, ~/.config/squatchserve, or SQUATCHSERVE_APPROVED_ORGS);
//! one fixed commit; every file goes through `CurlHub::download`, which
//! writes to a temporary name, checks the bytes against the Hub's SHA-256
//! (or git hash) and only then renames it. `--list` prints the repo's files
//! and sizes-by-hash only. A `PULLED.json` next to the files records repo,
//! commit and each file's hash.

use squatchserve_core::json::Value;
use squatchserve_server::hub::{safe_repo_path, CurlHub, Hub};
use squatchserve_server::safety::{parse_repo_id, RepoHashes};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn approved_orgs() -> BTreeSet<String> {
    let path = std::env::var_os("SQUATCHSERVE_APPROVED_ORGS").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".config/squatchserve/approved_orgs.json")
    });
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("can't read {}: {e}", path.display()));
    let v = squatchserve_core::json::parse(&text).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
    v.get("approved_orgs")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{}: no approved_orgs list", path.display()))
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let list = args.iter().any(|a| a == "--list");
    let pos: Vec<&String> = args.iter().filter(|a| *a != "--list").collect();
    if pos.len() < 2 || (!list && pos.len() < 3) {
        eprintln!("usage: pullfile <org/repo> <dest folder> <file>... [--list]");
        std::process::exit(2);
    }
    let repo = pos[0].as_str();
    let Some((org, _)) = parse_repo_id(repo) else {
        eprintln!("not an org/repo id: {repo:?}");
        std::process::exit(2);
    };
    if !approved_orgs().contains(org) {
        eprintln!("REFUSED: {org} is not on approved_orgs.json");
        std::process::exit(1);
    }
    let hub = CurlHub::default();
    let revision = hub.revision(repo).unwrap_or_else(|e| panic!("revision: {e}"));
    let all = hub.file_hashes(repo, &revision).unwrap_or_else(|e| panic!("file list: {e}"));
    println!("{repo} at {revision}: {} files", all.len());
    if list {
        for (p, (kind, h)) in &all {
            println!("  {p}  {kind}:{h}");
        }
        return;
    }
    let dest = PathBuf::from(pos[1]);
    let mut want = RepoHashes::new();
    for f in &pos[2..] {
        let Some((k, v)) = all.get_key_value(f.as_str()) else {
            eprintln!("{f:?} is not in {repo} at {revision}");
            std::process::exit(1);
        };
        if safe_repo_path(k).is_none() {
            eprintln!("refusing the path {k:?}");
            std::process::exit(1);
        }
        want.insert(k.clone(), v.clone());
    }
    hub.download(repo, &revision, &dest, &want).unwrap_or_else(|e| panic!("download: {e}"));
    let files = Value::obj(want.iter().map(|(p, (k, h))| (p.as_str(), Value::str(format!("{k}:{h}")))).collect::<Vec<_>>());
    let rec = Value::obj([("repo_id", Value::str(repo)), ("revision", Value::str(&revision)), ("files", files)]);
    std::fs::write(dest.join("PULLED.json"), squatchserve_server::safety::pretty(&rec)).expect("write PULLED.json");
    println!("downloaded and hash-checked {} file(s) into {}", want.len(), dest.display());
}
