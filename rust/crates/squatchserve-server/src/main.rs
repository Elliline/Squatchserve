//! `squatchserve`: the OpenAI-compatible server.
//!
//!   squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal]
//!                [--models-dir ~/models] [--config-dir ~/.config/squatchserve]
//!                [--max-context 262144] [--no-mtp] [--mtp-drafts 0-3] [--mtp-sampled-drafts 0-3] [--mtp-dir DIR]
//!                [--load NAME]
//!
//! Settings can also come from SQUATCHSERVE_HOST, SQUATCHSERVE_BACKEND,
//! SQUATCHSERVE_MODELS_DIR and SQUATCHSERVE_CONFIG_DIR.

use squatchserve_server::api::{App, Limits, Request};
use squatchserve_server::hub::CurlHub;
use squatchserve_server::log::Log;
use squatchserve_server::safety::Paths;
use squatchserve_server::{backends, http, EngineLoader};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    pub host: String,
    pub port: u16,
    pub backend: String,
    pub models_dir: PathBuf,
    pub config_dir: PathBuf,
    pub max_context: usize,
    pub load_mtp: bool,
    /// Tokens the MTP head drafts per step for greedy requests (0: off).
    pub mtp_drafts: usize,
    /// Drafts per step for sampled requests (0: off), checked by speculative
    /// sampling (same output distribution as without drafting).
    pub mtp_sampled_drafts: usize,
    /// Where to take the MTP head from if the model's files have none.
    pub mtp_dir: Option<PathBuf>,
    pub load: Option<String>,
}

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8111;

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

fn env_nonempty(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|s| !s.trim().is_empty())
}

pub fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut a = Args {
        host: env_nonempty("SQUATCHSERVE_HOST").unwrap_or_else(|| DEFAULT_HOST.into()),
        port: DEFAULT_PORT,
        backend: env_nonempty("SQUATCHSERVE_BACKEND").unwrap_or_else(|| "auto".into()),
        models_dir: env_nonempty("SQUATCHSERVE_MODELS_DIR").map(PathBuf::from).unwrap_or_else(|| home().join("models")),
        config_dir: env_nonempty("SQUATCHSERVE_CONFIG_DIR").map(PathBuf::from).unwrap_or_else(|| home().join(".config/squatchserve")),
        max_context: 262_144,
        load_mtp: true,
        mtp_drafts: 0,
        mtp_sampled_drafts: 0,
        mtp_dir: None,
        load: None,
    };
    let mut i = 0;
    while i < argv.len() {
        let (flag, inline) = match argv[i].split_once('=') {
            Some((f, v)) if argv[i].starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (argv[i].clone(), None),
        };
        let mut value = || -> Result<String, String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            i += 1;
            argv.get(i).cloned().ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--host" => {
                let v = value()?;
                if v.trim().is_empty() {
                    // An empty host would mean "every network interface"
                    return Err("--host must not be empty".into());
                }
                a.host = v;
            }
            "--port" => a.port = value()?.parse().map_err(|_| "--port must be a number from 1 to 65535".to_string())?,
            "--backend" => a.backend = value()?,
            "--models-dir" => a.models_dir = PathBuf::from(value()?),
            "--config-dir" => a.config_dir = PathBuf::from(value()?),
            "--max-context" => a.max_context = value()?.parse().map_err(|_| "--max-context must be a number".to_string())?,
            "--no-mtp" => a.load_mtp = false,
            "--mtp-drafts" => {
                a.mtp_drafts = value()?.parse().map_err(|_| "--mtp-drafts must be a number from 0 to 3".to_string())?;
                if a.mtp_drafts > 3 {
                    return Err("--mtp-drafts must be a number from 0 to 3".into());
                }
            }
            "--mtp-sampled-drafts" => {
                a.mtp_sampled_drafts = value()?.parse().map_err(|_| "--mtp-sampled-drafts must be a number from 0 to 3".to_string())?;
                if a.mtp_sampled_drafts > 3 {
                    return Err("--mtp-sampled-drafts must be a number from 0 to 3".into());
                }
            }
            "--mtp-dir" => a.mtp_dir = Some(PathBuf::from(value()?)),
            "--load" => a.load = Some(value()?),
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if !backends::NAMES.contains(&a.backend.as_str()) {
        return Err(format!("unknown backend {:?}; choose one of {}", a.backend, backends::NAMES.join(", ")));
    }
    if a.max_context < 1024 {
        return Err("--max-context must be at least 1024".into());
    }
    Ok(a)
}

const USAGE: &str = "usage: squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal] \
[--models-dir DIR] [--config-dir DIR] [--max-context N] [--no-mtp] [--mtp-drafts 0-3] [--mtp-sampled-drafts 0-3] [--mtp-dir DIR] [--load NAME]";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("{e}");
            }
            eprintln!("{USAGE}");
            std::process::exit(if e.is_empty() { 0 } else { 2 });
        }
    };
    let log = Arc::new(Log::new());
    let models_dir = std::fs::canonicalize(&args.models_dir).unwrap_or_else(|_| args.models_dir.clone());
    let paths = Paths {
        models_dir,
        approved_orgs_file: args.config_dir.join("approved_orgs.json"),
        pull_records_file: args.config_dir.join("pull_records.json"),
    };
    if !paths.approved_orgs_file.exists() {
        log.warn(&format!(
            "{} does not exist: no Hugging Face org is approved, so every pull will be refused. Copy approved_orgs.json there to allow pulls.",
            paths.approved_orgs_file.display()
        ));
    }
    let loader = Arc::new(EngineLoader {
        backend_setting: args.backend.clone(),
        load_mtp: args.load_mtp,
        mtp_drafts: args.mtp_drafts,
        mtp_sampled_drafts: args.mtp_sampled_drafts,
        mtp_dir: args.mtp_dir.clone(),
        max_context: args.max_context,
        max_queue: 32,
        log: Some(log.clone()),
    });
    if (args.mtp_drafts > 0 || args.mtp_sampled_drafts > 0) && !args.load_mtp {
        log.warn("--mtp-drafts / --mtp-sampled-drafts have no effect with --no-mtp (the head isn't loaded)");
    }
    if args.mtp_dir.is_some() && ((args.mtp_drafts == 0 && args.mtp_sampled_drafts == 0) || !args.load_mtp) {
        log.warn("--mtp-dir is only used with --mtp-drafts or --mtp-sampled-drafts 1-3 (and without --no-mtp)");
    }
    let app = Arc::new(App::new(paths, log.clone(), Arc::new(CurlHub::default()), loader, Limits::default()));
    if let Some(w) = app.hosts.add_configured_host(&args.host) {
        log.warn(&w);
    }
    if args.host != DEFAULT_HOST {
        log.warn(&format!("Listening on {}, not just this machine. There is no login on this API.", args.host));
    }
    log.info(&format!("backend setting: {} (compiled in: {})", args.backend, backends::compiled().join(", ")));
    if let Some(name) = &args.load {
        let body = format!("{{\"name\":{}}}", squatchserve_core::json::to_string(&squatchserve_core::json::Value::str(name.clone())));
        let r = app.handle(Request {
            method: "POST".into(),
            path: "/api/load".into(),
            headers: vec![("Host".into(), "localhost".into()), ("Content-Type".into(), "application/json".into())],
            body: body.into_bytes(),
        });
        if r.status != 200 {
            log.error(&format!("could not load {name:?} at start: {}", r.body_text()));
            std::process::exit(1);
        }
    }
    if let Err(e) = http::serve(app, &args.host, args.port) {
        log.error(&e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Result<Args, String> {
        parse_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    // These read SQUATCHSERVE_HOST, so they run in one test to avoid races.
    #[test]
    fn host_defaults_and_settings() {
        unsafe { std::env::remove_var("SQUATCHSERVE_HOST") };
        let a = args(&[]).unwrap();
        assert_eq!(a.host, "127.0.0.1");
        assert_eq!(a.port, 8111);
        assert_eq!(args(&["--host", "0.0.0.0"]).unwrap().host, "0.0.0.0");
        assert_eq!(args(&["--host=10.0.0.6"]).unwrap().host, "10.0.0.6");
        unsafe { std::env::set_var("SQUATCHSERVE_HOST", "192.168.1.50") };
        assert_eq!(args(&[]).unwrap().host, "192.168.1.50");
        unsafe { std::env::set_var("SQUATCHSERVE_HOST", "") };
        assert_eq!(args(&[]).unwrap().host, "127.0.0.1");
        assert!(args(&["--host", ""]).is_err());
        unsafe { std::env::remove_var("SQUATCHSERVE_HOST") };
        assert!(args(&["--backend", "tpu"]).is_err());
        assert_eq!(args(&["--backend", "cpu"]).unwrap().backend, "cpu");
    }

    #[test]
    fn no_hardcoded_wide_open_address() {
        let src = include_str!("main.rs");
        let bad = ["host", "=", "\"0.0.0.0\""].concat();
        assert!(!src.contains(&bad));
    }
}
