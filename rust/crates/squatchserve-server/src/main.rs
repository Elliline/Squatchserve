//! `squatchserve`: the OpenAI-compatible server.
//!
//!   squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal]
//!                [--models-dir ~/models] [--config-dir ~/.config/squatchserve]
//!                [--max-context 262144] [--no-mtp] [--mtp 0-7|aN] [--mtp-sampled-drafts 0-7|aN]
//!                [--mtp-dir DIR] [--weights bf16|fp8|q8|q4] [--ple-prefetch auto|on|off] [--load NAME]
//!
//! Settings can also come from SQUATCHSERVE_HOST, SQUATCHSERVE_BACKEND,
//! SQUATCHSERVE_MODELS_DIR, SQUATCHSERVE_CONFIG_DIR, SQUATCHSERVE_MTP,
//! SQUATCHSERVE_MTP_SAMPLED, SQUATCHSERVE_WEIGHTS and SQUATCHSERVE_PLE_PREFETCH.
//! Drafting defaults per backend: `squatchserve_core::spec::default_drafts`.

use squatchserve_server::api::{App, Limits, Request};
use squatchserve_server::hub::CurlHub;
use squatchserve_server::log::Log;
use squatchserve_server::safety::Paths;
use squatchserve_core::model::WeightFormat;
use squatchserve_core::ple::PlePrefetch;
use squatchserve_core::spec::MtpOptions;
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
    pub ple_prefetch: PlePrefetch,
    /// Tokens the MTP head drafts per step for greedy requests (Some(0) =
    /// off); None: the backend's default.
    pub mtp_drafts: Option<usize>,
    pub mtp_adaptive: bool,
    /// Drafts per step for sampled requests (Some(0) = off; None: the
    /// backend's default), checked by speculative sampling (same output
    /// distribution as without drafting).
    pub mtp_sampled_drafts: Option<usize>,
    pub mtp_sampled_adaptive: bool,
    /// Where to take the MTP head from if the model's files have none.
    pub mtp_dir: Option<PathBuf>,
    /// How bf16 weights are kept (bf16 = exact; fp8, q8 = 8-bit and q4 = 4-bit: faster, lossy).
    pub weights: WeightFormat,
    pub load: Option<String>,
}

/// `--mtp` / SQUATCHSERVE_MTP: "0"/"off", "N" or "aN" -> (drafts, adaptive).
fn parse_mtp(v: &str) -> Result<(usize, bool), String> {
    let o = MtpOptions::parse(v)?;
    Ok((o.as_ref().map_or(0, |o| o.max_drafts), o.is_some_and(|o| o.adaptive)))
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
        ple_prefetch: PlePrefetch::from_env(),
        mtp_drafts: None,
        mtp_adaptive: false,
        mtp_sampled_drafts: None,
        mtp_sampled_adaptive: false,
        mtp_dir: None,
        weights: match env_nonempty("SQUATCHSERVE_WEIGHTS") {
            Some(v) => WeightFormat::parse(&v).ok_or_else(|| "SQUATCHSERVE_WEIGHTS must be bf16, fp8, q8 or q4".to_string())?,
            None => WeightFormat::Bf16,
        },
        load: None,
    };
    if let Some(v) = env_nonempty("SQUATCHSERVE_MTP") {
        let (n, ad) = parse_mtp(&v).map_err(|e| format!("SQUATCHSERVE_MTP: {e}"))?;
        (a.mtp_drafts, a.mtp_adaptive) = (Some(n), ad);
    }
    if let Some(v) = env_nonempty("SQUATCHSERVE_MTP_SAMPLED") {
        let (n, ad) = parse_mtp(&v).map_err(|e| format!("SQUATCHSERVE_MTP_SAMPLED: {e}"))?;
        (a.mtp_sampled_drafts, a.mtp_sampled_adaptive) = (Some(n), ad);
    }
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
            "--ple-prefetch" => {
                let v = value()?;
                a.ple_prefetch = PlePrefetch::parse(&v).ok_or_else(|| format!("--ple-prefetch must be auto, on or off (not {v:?})"))?;
            }
            "--weights" => a.weights = WeightFormat::parse(&value()?).ok_or_else(|| "--weights must be bf16 (exact), fp8, q8 or q4".to_string())?,
            "--mtp" | "--mtp-drafts" => {
                let (n, ad) = parse_mtp(&value()?).map_err(|e| format!("{flag}: {e}"))?;
                (a.mtp_drafts, a.mtp_adaptive) = (Some(n), ad);
            }
            "--mtp-sampled-drafts" => {
                let (n, ad) = parse_mtp(&value()?).map_err(|e| format!("{flag}: {e}"))?;
                (a.mtp_sampled_drafts, a.mtp_sampled_adaptive) = (Some(n), ad);
            }
            "--mtp-dir" => {
                // resolved once at start: a real folder, not a path that
                // can change under the running server
                let p = PathBuf::from(value()?);
                let c = std::fs::canonicalize(&p).map_err(|e| format!("--mtp-dir {}: {e}", p.display()))?;
                if !c.is_dir() {
                    return Err(format!("--mtp-dir {}: not a folder", p.display()));
                }
                a.mtp_dir = Some(c);
            }
            "--load" => a.load = Some(value()?),
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    if !backends::NAMES.contains(&a.backend.as_str()) {
        return Err(format!("unknown backend {:?}; choose one of {}", a.backend, backends::NAMES.join(", ")));
    }
    if (a.mtp_drafts.is_some_and(|n| n > 0) || a.mtp_sampled_drafts.is_some_and(|n| n > 0)) && !a.load_mtp {
        return Err("--mtp / --mtp-sampled-drafts need the MTP head (drop --no-mtp)".into());
    }
    if !a.load_mtp {
        (a.mtp_drafts, a.mtp_sampled_drafts) = (Some(0), Some(0));
    }
    if a.max_context < 1024 {
        return Err("--max-context must be at least 1024".into());
    }
    Ok(a)
}

const USAGE: &str = "usage: squatchserve [--host 127.0.0.1] [--port 8111] [--backend auto|cpu|cuda|rocm|vulkan|metal] \
[--models-dir DIR] [--config-dir DIR] [--max-context N] [--no-mtp] [--mtp 0-7|aN] [--mtp-sampled-drafts 0-7|aN] [--mtp-dir DIR] \
[--weights bf16|fp8|q8|q4] [--ple-prefetch auto|on|off] [--load NAME]";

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
        ple_prefetch: args.ple_prefetch,
        mtp_drafts: args.mtp_drafts,
        mtp_adaptive: args.mtp_adaptive,
        mtp_sampled_drafts: args.mtp_sampled_drafts,
        mtp_sampled_adaptive: args.mtp_sampled_adaptive,
        mtp_dir: args.mtp_dir.clone(),
        weights: args.weights,
        max_context: args.max_context,
        max_queue: 32,
        log: Some(log.clone()),
    });
    if args.mtp_dir.is_some() && (!args.load_mtp || (args.mtp_drafts == Some(0) && args.mtp_sampled_drafts == Some(0))) {
        log.warn("--mtp-dir is only used while drafting is on (and without --no-mtp)");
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
        // n-gram prefetch: safe "auto" unless set
        unsafe { std::env::remove_var("SQUATCHSERVE_PLE_PREFETCH") };
        assert_eq!(args(&[]).unwrap().ple_prefetch, PlePrefetch::Auto);
        assert_eq!(args(&["--ple-prefetch", "off"]).unwrap().ple_prefetch, PlePrefetch::Never);
        assert_eq!(args(&["--ple-prefetch=on"]).unwrap().ple_prefetch, PlePrefetch::Always);
        assert!(args(&["--ple-prefetch", "lots"]).is_err());
        // drafting: greedy and sampled settings are separate
        unsafe { std::env::remove_var("SQUATCHSERVE_MTP") };
        unsafe { std::env::set_var("SQUATCHSERVE_MTP_SAMPLED", "a3") };
        let a = args(&[]).unwrap();
        assert_eq!((a.mtp_sampled_drafts, a.mtp_sampled_adaptive), (Some(3), true));
        assert_eq!(a.mtp_drafts, None);
        unsafe { std::env::set_var("SQUATCHSERVE_MTP", "a2") };
        let a = args(&["--mtp-sampled-drafts", "1"]).unwrap();
        assert_eq!((a.mtp_drafts, a.mtp_adaptive), (Some(2), true));
        assert_eq!((a.mtp_sampled_drafts, a.mtp_sampled_adaptive), (Some(1), false));
        unsafe { std::env::remove_var("SQUATCHSERVE_MTP") };
        unsafe { std::env::remove_var("SQUATCHSERVE_MTP_SAMPLED") };
        assert!(args(&["--mtp-sampled-drafts", "a9"]).is_err());
    }

    #[test]
    fn no_hardcoded_wide_open_address() {
        let src = include_str!("main.rs");
        let bad = ["host", "=", "\"0.0.0.0\""].concat();
        assert!(!src.contains(&bad));
    }
}
