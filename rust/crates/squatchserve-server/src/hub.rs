//! Talking to the Hugging Face Hub.
//!
//! Downloads go through the system's `curl` program rather than a Rust TLS
//! stack: the Rust TLS crates bring in licenses outside MIT/Apache/BSD (ISC,
//! OpenSSL), and curl is on every machine we run on. curl is run directly
//! (no shell), with:
//!   -q              ignore any ~/.curlrc
//!   --proto =https  only https, also after redirects (--proto-redir)
//!   --fail          an HTTP error is an error, not a saved error page
//! URLs are built only from validated repo ids, commit ids and file paths.
//!
//! `Hub` is a trait so the security tests can use a fake hub.

use crate::safety::RepoHashes;
use squatchserve_core::json::{self, Value};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub trait Hub: Send + Sync {
    /// The commit the repo's main branch points to now.
    fn revision(&self, repo: &str) -> Result<String, String>;
    /// Every file of the repo at that commit with the Hub's hash.
    fn file_hashes(&self, repo: &str, revision: &str) -> Result<RepoHashes, String>;
    /// Download every file of the repo at that commit into `local_dir`.
    fn download(&self, repo: &str, revision: &str, local_dir: &Path, files: &RepoHashes) -> Result<(), String>;
}

pub struct CurlHub {
    pub endpoint: String,
}

impl Default for CurlHub {
    fn default() -> Self {
        CurlHub { endpoint: "https://huggingface.co".into() }
    }
}

fn is_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A repo file path we are willing to write: relative, plain components, no
/// "..", not inside a top-level ".cache".
pub fn safe_repo_path(p: &str) -> Option<PathBuf> {
    if p.is_empty() || p.contains('\0') || p.contains('\\') || p.starts_with('/') {
        return None;
    }
    if p.split('/').any(|c| c.is_empty() || c == "." || c == "..") {
        return None;
    }
    let path = PathBuf::from(p);
    let mut parts = 0;
    for c in path.components() {
        match c {
            Component::Normal(s) => {
                let s = s.to_str()?;
                if s.is_empty() || s == "." || s == ".." {
                    return None;
                }
                parts += 1;
            }
            _ => return None,
        }
    }
    if parts == 0 || p.starts_with(".cache/") || p == ".cache" {
        return None;
    }
    Some(path)
}

/// Percent-encode each path component (unreserved characters kept).
fn encode_path(p: &str) -> String {
    p.split('/')
        .map(|c| {
            c.bytes()
                .map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') { (b as char).to_string() } else { format!("%{b:02X}") })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// The commit id from the Hub's model info; refuse anything else.
pub fn revision_from_info(v: &Value, repo: &str) -> Result<String, String> {
    let sha = v.get("sha").and_then(Value::as_str).unwrap_or("");
    if !is_commit(sha) {
        return Err(format!("the Hub gave no commit id for {repo}; try again"));
    }
    Ok(sha.to_string())
}

impl CurlHub {
    fn curl(&self, args: &[&str]) -> Result<Vec<u8>, String> {
        let out = Command::new("curl")
            .arg("-q")
            .args(["--silent", "--show-error", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2", "--max-redirs", "10"])
            // give up on a stalled transfer (under 1 KB/s for 2 minutes) or an unreachable host
            .args(["--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120"])
            .args(args)
            .output()
            .map_err(|e| format!("can't run curl: {e}"))?;
        if !out.status.success() {
            return Err(format!("download failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        Ok(out.stdout)
    }

    fn get_json(&self, url: &str) -> Result<(Value, Option<String>), String> {
        // headers to a temp file so we can follow the Link: rel="next" pagination
        // headers go to a file in a fresh private folder (mode 0700), not shared /tmp
        let dir = std::env::temp_dir().join(format!("squatchserve-{}-{}", std::process::id(), rand_suffix()));
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new().mode(0o700).create(&dir).map_err(|e| format!("can't create a temporary folder: {e}"))?;
        }
        let hdr = dir.join("headers");
        let hdr_s = hdr.to_string_lossy().into_owned();
        let body = self.curl(&["--max-time", "120", "--max-filesize", "100000000", "--dump-header", &hdr_s, url]);
        let headers = std::fs::read_to_string(&hdr).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        let body = body?;
        let text = String::from_utf8(body).map_err(|_| "the Hub sent a non-UTF-8 reply".to_string())?;
        let v = json::parse(&text).map_err(|e| format!("the Hub sent bad JSON: {e}"))?;
        let next = headers.lines().filter(|l| l.to_ascii_lowercase().starts_with("link:")).find_map(|l| {
            l.split(',').find(|part| part.contains("rel=\"next\"")).and_then(|part| {
                let s = part.find('<')? + 1;
                let e = part.find('>')?;
                part.get(s..e).map(str::to_string)
            })
        });
        // only follow pagination on the same endpoint
        let next = next.filter(|u| u.starts_with(&format!("{}/api/", self.endpoint)));
        Ok((v, next))
    }
}

fn rand_suffix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

impl Hub for CurlHub {
    fn revision(&self, repo: &str) -> Result<String, String> {
        let (v, _) = self.get_json(&format!("{}/api/models/{repo}", self.endpoint))?;
        revision_from_info(&v, repo)
    }

    fn file_hashes(&self, repo: &str, revision: &str) -> Result<RepoHashes, String> {
        if !is_commit(revision) {
            return Err("bad revision".into());
        }
        let mut out = RepoHashes::new();
        let mut url = Some(format!("{}/api/models/{repo}/tree/{revision}?recursive=true", self.endpoint));
        let mut pages = 0;
        while let Some(u) = url.take() {
            pages += 1;
            if pages > 1000 {
                return Err("the Hub's file list never ended".into());
            }
            let (v, next) = self.get_json(&u)?;
            for e in v.as_array().ok_or("the Hub's file list is not a list")? {
                if e.get("type").and_then(Value::as_str) != Some("file") {
                    continue;
                }
                let path = e.get("path").and_then(Value::as_str).ok_or("file without a path")?.to_string();
                let lfs = e.get("lfs").and_then(|l| l.get("oid")).and_then(Value::as_str);
                match lfs {
                    Some(sha) => out.insert(path, ("sha256".into(), sha.to_string())),
                    None => out.insert(path, ("git-sha1".into(), e.get("oid").and_then(Value::as_str).unwrap_or("").to_string())),
                };
            }
            url = next;
        }
        Ok(out)
    }

    fn download(&self, repo: &str, revision: &str, local_dir: &Path, files: &RepoHashes) -> Result<(), String> {
        if !is_commit(revision) {
            return Err("bad revision".into());
        }
        std::fs::create_dir_all(local_dir).map_err(|e| format!("can't create {}: {e}", local_dir.display()))?;
        for (rel, (kind, want)) in files {
            let Some(relp) = safe_repo_path(rel) else {
                return Err(format!("the repo has a file path we won't write: {rel:?}"));
            };
            let dest = local_dir.join(&relp);
            // never write through a symlink anywhere below the model folder
            let mut cur = local_dir.to_path_buf();
            for c in relp.parent().map(|p| p.components().collect::<Vec<_>>()).unwrap_or_default() {
                cur.push(c);
                match std::fs::symlink_metadata(&cur) {
                    Ok(m) if m.file_type().is_symlink() => return Err(format!("{} is a symlink; delete the folder and pull again", cur.display())),
                    Ok(m) if !m.is_dir() => return Err(format!("{} is not a folder", cur.display())),
                    Ok(_) => {}
                    Err(_) => std::fs::create_dir(&cur).map_err(|e| format!("can't create {}: {e}", cur.display()))?,
                }
            }
            if let Ok(m) = std::fs::symlink_metadata(&dest) {
                if !m.file_type().is_file() {
                    return Err(format!("{} is a symlink or special file; delete the folder and pull again", dest.display()));
                }
                // keep a file that already has the right contents
                if let Ok((d, s1)) = crate::safety::hash_file(&dest, kind == "git-sha1") {
                    let ok = if kind == "sha256" { crate::safety::hex(&d) == *want } else { s1.as_deref() == Some(want.as_str()) };
                    if ok {
                        continue;
                    }
                }
            }
            let tmp = dest.with_file_name(format!(".{}.squatchserve-part", relp.file_name().and_then(|n| n.to_str()).unwrap_or("file")));
            let _ = std::fs::remove_file(&tmp);
            let url = format!("{}/{repo}/resolve/{revision}/{}", self.endpoint, encode_path(rel));
            let tmp_s = tmp.to_string_lossy().into_owned();
            if let Err(e) = self.curl(&["--retry", "3", "--output", &tmp_s, &url]) {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("{rel}: {e}"));
            }
            // check what arrived before it takes the real name
            let (d, s1) = crate::safety::hash_file(&tmp, kind == "git-sha1").map_err(|e| format!("{rel}: {e}"))?;
            let ok = if kind == "sha256" { crate::safety::hex(&d) == *want } else { s1.as_deref() == Some(want.as_str()) };
            if !ok {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("{rel}: downloaded file doesn't match the Hub's hash"));
            }
            std::fs::rename(&tmp, &dest).map_err(|e| format!("{rel}: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repo_paths() {
        assert!(safe_repo_path("config.json").is_some());
        assert!(safe_repo_path("sub/dir/x.py").is_some());
        assert!(safe_repo_path(".gitattributes").is_some());
        for bad in ["", "/etc/passwd", "../x", "a/../b", "a\\b", ".cache/x", "a//b", "./x"] {
            assert!(safe_repo_path(bad).is_none(), "{bad:?}");
        }
        assert_eq!(encode_path("a b/c+d.json"), "a%20b/c%2Bd.json");
    }
}
