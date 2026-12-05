//! One-line log entries to stderr (and, in tests, to memory).
//!
//! Every entry is forced onto one line: values that come from requests are
//! written with `{:?}` (quoted and escaped) by the callers, and as a last
//! line of defence any newline left in a message is escaped here, so a
//! request can never fake a second log entry.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Info,
    Warning,
    Error,
}

#[derive(Default)]
pub struct Log {
    captured: Mutex<Option<Vec<(Level, String)>>>,
    quiet: bool,
}

impl Log {
    pub fn new() -> Self {
        Log::default()
    }

    /// For tests: keep entries in memory instead of printing them.
    pub fn capturing() -> Self {
        Log { captured: Mutex::new(Some(Vec::new())), quiet: true }
    }

    pub fn entries(&self) -> Vec<(Level, String)> {
        self.captured.lock().ok().and_then(|g| g.clone()).unwrap_or_default()
    }

    pub fn text(&self) -> String {
        self.entries().into_iter().map(|(_, m)| m).collect::<Vec<_>>().join("\n")
    }

    pub fn log(&self, level: Level, msg: &str) {
        let msg = msg.replace('\r', "\\r").replace('\n', "\\n");
        if let Ok(mut g) = self.captured.lock() {
            if let Some(v) = g.as_mut() {
                v.push((level, msg.clone()));
            }
        }
        if !self.quiet {
            let name = match level {
                Level::Info => "INFO",
                Level::Warning => "WARNING",
                Level::Error => "ERROR",
            };
            eprintln!("{} [{name}] {msg}", timestamp());
        }
    }

    pub fn info(&self, msg: &str) {
        self.log(Level::Info, msg)
    }
    pub fn warn(&self, msg: &str) {
        self.log(Level::Warning, msg)
    }
    pub fn error(&self, msg: &str) {
        self.log(Level::Error, msg)
    }
}

/// UTC time as "YYYY-MM-DD HH:MM:SS".
pub fn timestamp() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format_utc(secs, false)
}

/// UTC time in ISO 8601 ("2026-12-05T06:41:00+00:00"), like Python's isoformat.
pub fn iso_now() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    format!("{}.{:06}+00:00", format_utc(d.as_secs(), true), d.subsec_micros())
}

fn format_utc(secs: u64, iso: bool) -> String {
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let (h, m, s) = (rem / 3600, (rem / 60) % 60, rem % 60);
    // civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    let sep = if iso { 'T' } else { ' ' };
    format!("{y:04}-{mo:02}-{d:02}{sep}{h:02}:{m:02}:{s:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates() {
        assert_eq!(format_utc(0, false), "1970-01-01 00:00:00");
        assert_eq!(format_utc(1_796_452_860, true), "2026-12-05T06:41:00");
    }
    #[test]
    fn one_line() {
        let l = Log::capturing();
        l.warn("a\nb\rc");
        assert_eq!(l.text(), "a\\nb\\rc");
    }
}
