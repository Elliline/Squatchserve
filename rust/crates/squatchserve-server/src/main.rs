//! `squatchserve`: the OpenAI-compatible server.
//!
//!   squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal]
//!                [--models-dir ~/models] [--config-dir ~/.config/squatchserve]
//!                [--max-context 262144] [--mtp 0-4] [--no-mtp] [--weights bf16|fp8|q8|q4] [--load NAME]
//!
//! Settings can also come from SQUATCHSERVE_HOST, SQUATCHSERVE_BACKEND,
//! SQUATCHSERVE_MODELS_DIR and SQUATCHSERVE_CONFIG_DIR.

use squatchserve_server::api::{App, Limits, Request};
use squatchserve_server::hub::CurlHub;
use squatchserve_server::log::Log;
use squatchserve_server::safety::Paths;
use squatchserve_core::model::WeightFormat;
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
    /// Tokens the MTP head drafts per step (0 = off).
    pub mtp_drafts: usize,
    /// How bf16 weights are kept (bf16 = exact; fp8, q8 = 8-bit and q4 = 4-bit: faster, lossy).
    pub weights: WeightFormat,
    pub load: Option<String>,
}

/// MTP drafts per step unless set (--mtp N or SQUATCHSERVE_MTP). One draft
/// measured best on Halo (Vulkan and ROCm, bf16 weights: +20% writing speed,
/// same greedy text); 2-3 drafts lose more to rejected drafts than they win.
pub const DEFAULT_MTP_DRAFTS: usize = 1;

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
        mtp_drafts: match env_nonempty("SQUATCHSERVE_MTP") {
            Some(v) => v.trim().parse().map_err(|_| "SQUATCHSERVE_MTP must be a number of drafts (0 = off)".to_string())?,
            None => DEFAULT_MTP_DRAFTS,
        },
        weights: match env_nonempty("SQUATCHSERVE_WEIGHTS") {
            Some(v) => WeightFormat::parse(&v).ok_or_else(|| "SQUATCHSERVE_WEIGHTS must be bf16, fp8, q8 or q4".to_string())?,
            None => WeightFormat::Bf16,
        },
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
            "--no-mtp" => {
                a.load_mtp = false;
                a.mtp_drafts = 0;
            }
            "--weights" => a.weights = WeightFormat::parse(&value()?).ok_or_else(|| "--weights must be bf16 (exact), fp8, q8 or q4".to_string())?,
            "--mtp" => a.mtp_drafts = value()?.parse().map_err(|_| "--mtp must be a number of drafts (0 = off)".to_string())?,
            "--load" => a.load = Some(value()?),
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if !backends::NAMES.contains(&a.backend.as_str()) {
        return Err(format!("unknown backend {:?}; choose one of {}", a.backend, backends::NAMES.join(", ")));
    }
    if a.mtp_drafts > squatchserve_core::engine::MAX_MTP_DRAFTS {
        return Err("--mtp must be 0 (off) to 4 drafts".into());
    }
    if a.mtp_drafts > 0 && !a.load_mtp {
        return Err("--mtp needs the MTP head (drop --no-mtp)".into());
    }
    if a.max_context < 1024 {
        return Err("--max-context must be at least 1024".into());
    }
    Ok(a)
}

const USAGE: &str = "usage: squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal] \
[--models-dir DIR] [--config-dir DIR] [--max-context N] [--mtp 0-4] [--no-mtp] [--weights bf16|fp8|q8|q4] [--load NAME]";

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
    let loader = Arc::new(EngineLoader { backend_setting: args.backend.clone(), load_mtp: args.load_mtp, mtp_drafts: args.mtp_drafts, weights: args.weights, max_context: args.max_context, max_queue: 32 });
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
