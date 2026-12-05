//! Only answer requests addressed to this machine (DNS-rebinding protection).
//!
//! A web page can point its own domain name at 127.0.0.1 and then talk to
//! us with the browser's help. The browser still sends the page's domain in
//! the Host header, so refusing every Host that isn't a local name (or the
//! address we were told to listen on) blocks that. Port of the Python
//! server's HostCheckMiddleware.

use std::collections::BTreeSet;
use std::net::Ipv6Addr;
use std::sync::RwLock;

pub const LOCAL_HOST_NAMES: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];
/// Listen addresses that mean "every interface": never valid as a Host header.
const WILDCARD_HOSTS: [&str; 2] = ["0.0.0.0", "[::]"];

fn is_port(s: &str) -> bool {
    (1..=5).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

/// Lower-case a host name; put IPv6 addresses in [brackets], written the
/// short way (so [0:0:0:0:0:0:0:1] and [::1] match). None if malformed.
pub fn normalize_host_name(name: &str) -> Option<String> {
    let name = name.trim().to_lowercase();
    if name.is_empty() {
        return None;
    }
    let inner = if name.starts_with('[') && name.ends_with(']') && name.len() >= 2 { &name[1..name.len() - 1] } else { name.as_str() };
    if inner.contains(':') {
        return inner.parse::<Ipv6Addr>().ok().map(|a| format!("[{a}]"));
    }
    if name.contains('[') || name.contains(']') {
        return None;
    }
    Some(name)
}

/// The host part of a Host header ("localhost:8111" -> "localhost",
/// "[::1]:8111" -> "[::1]"), or None if the header is malformed.
pub fn host_header_name(value: &str) -> Option<String> {
    let name = if value.starts_with('[') {
        let end = value.find(']')?;
        let (name, rest) = value.split_at(end + 1);
        if !rest.is_empty() && !(rest.starts_with(':') && is_port(&rest[1..])) {
            return None;
        }
        name
    } else {
        match value.split_once(':') {
            Some((name, port)) => {
                if !is_port(port) {
                    return None;
                }
                name
            }
            None => value,
        }
    };
    normalize_host_name(name)
}

/// The names this server answers to.
#[derive(Default)]
pub struct HostPolicy {
    configured: RwLock<BTreeSet<String>>,
}

impl HostPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Also accept requests addressed to the --host we listen on. Wildcards
    /// (0.0.0.0, ::) are not host names, so they add nothing. Returns a
    /// warning to log, if any.
    pub fn add_configured_host(&self, host: &str) -> Option<String> {
        let name = normalize_host_name(host)?;
        if WILDCARD_HOSTS.contains(&name.as_str()) {
            let allowed: Vec<String> = self.allowed().into_iter().collect();
            return Some(format!(
                "Listening on {host}: requests are still only accepted when addressed to {} (DNS-rebinding protection)",
                allowed.join(", ")
            ));
        }
        self.configured.write().expect("host lock").insert(name);
        None
    }

    pub fn allowed(&self) -> BTreeSet<String> {
        let mut s: BTreeSet<String> = LOCAL_HOST_NAMES.iter().map(|s| s.to_string()).collect();
        s.extend(self.configured.read().expect("host lock").iter().cloned());
        s
    }

    /// Check the Host header(s) of a request. Ok(()) or the refusal text
    /// (for the 403 body) and the log line.
    pub fn check(&self, host_headers: &[String]) -> Result<(), (String, String)> {
        if host_headers.len() == 1 {
            if let Some(name) = host_header_name(&host_headers[0]) {
                if self.allowed().contains(&name) {
                    return Ok(());
                }
            }
        }
        let shown = match host_headers.len() {
            0 => "no Host header".to_string(),
            1 => format!("{:?}", host_headers[0]),
            n => format!("{n} Host headers"),
        };
        let allowed: Vec<String> = self.allowed().into_iter().collect();
        let body = format!(
            "Refused: this request was addressed to {shown}. SquatchServe only answers requests addressed to {} \
             (with or without the port). This blocks web pages from reaching it through DNS rebinding.",
            allowed.join(", ")
        );
        Err((body, format!("REFUSED request: Host {shown} is not allowed")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_host_headers() {
        assert_eq!(host_header_name("localhost:8111").as_deref(), Some("localhost"));
        assert_eq!(host_header_name("[::1]:8111").as_deref(), Some("[::1]"));
        assert_eq!(host_header_name("[0:0:0:0:0:0:0:1]").as_deref(), Some("[::1]"));
        assert_eq!(host_header_name("LOCALHOST").as_deref(), Some("localhost"));
        for bad in ["localhost:8111:1", "localhost:abc", "localhost:", "[::1", "[::1]x", "[evil]:8111", "", "::1"] {
            let n = host_header_name(bad);
            assert!(n.is_none() || !HostPolicy::new().allowed().contains(n.as_ref().unwrap()), "{bad:?} -> {n:?}");
        }
    }
}
