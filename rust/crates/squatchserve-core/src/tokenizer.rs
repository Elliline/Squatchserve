//! Qwen4's tokenizer: tiktoken-style byte-pair encoding over the model's
//! `tiktoken.model` vocabulary, with Qwen's pre-split pattern and its control
//! ("special") tokens.
//!
//! This follows `tokenization_qwen4.py` from the model repo, which builds a
//! `tiktoken.Encoding` with:
//!   - mergeable ranks from tiktoken.model (base64 token, rank per line),
//!   - 276 special/reserved ids after the base vocabulary (names from
//!     tokenizer_config.json's added_tokens_decoder, the rest
//!     `<|reserved_token_N|>`),
//!   - the pre-split pattern below.
//!
//! The pattern uses a look-ahead (`\s+(?!\S)`) that plain regex engines
//! don't support, so the splitter below is written out by hand, alternative
//! by alternative, matching what a backtracking engine (tiktoken uses
//! fancy-regex) does. Character classes (\p{L}, \p{M}, \p{N}, \s) come from
//! regex-syntax's Unicode tables, the same tables tiktoken's regex engine uses.
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! |\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```

use crate::error::{Error, Result};
use crate::json::{self, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

/// Number of special/reserved ids after the base vocabulary (hardcoded in
/// Qwen's tokenizer: 248044 base + 276 = 248320).
const NUM_RESERVED_SPECIAL: usize = 276;

pub struct Tokenizer {
    /// token bytes -> rank (= token id)
    ranks: HashMap<Vec<u8>, u32>,
    /// token id -> bytes (base tokens and special tokens)
    decoder: Vec<Vec<u8>>,
    /// special token text -> id
    special: HashMap<String, u32>,
    /// special token texts, longest first (for splitting text with control tokens)
    special_sorted: Vec<(String, u32)>,
    num_base: usize,
}

impl Tokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        if !dir.join("tiktoken.model").exists() && dir.join("tokenizer.json").exists() {
            // MLX / Unsloth folders carry only the Hugging Face file
            let json = std::fs::read_to_string(dir.join("tokenizer.json"))
                .map_err(|e| Error::io(format!("can't read {}/tokenizer.json: {e}", dir.display())))?;
            return Self::from_hf_json(&json);
        }
        let vocab = std::fs::read_to_string(dir.join("tiktoken.model"))
            .map_err(|e| Error::io(format!("can't read {}/tiktoken.model: {e}", dir.display())))?;
        let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .map_err(|e| Error::io(format!("can't read {}/tokenizer_config.json: {e}", dir.display())))?;
        Self::from_parts(&vocab, &cfg)
    }

    pub fn from_parts(tiktoken_model: &str, tokenizer_config: &str) -> Result<Self> {
        let mut ranks = HashMap::new();
        let mut decoder: Vec<Vec<u8>> = Vec::new();
        for (lineno, line) in tiktoken_model.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let (b64, rank) = line
                .split_once(' ')
                .ok_or_else(|| Error::model(format!("tiktoken.model line {}: expected '<base64> <rank>'", lineno + 1)))?;
            let bytes = base64_decode(b64).ok_or_else(|| Error::model(format!("tiktoken.model line {}: bad base64", lineno + 1)))?;
            let rank: u32 = rank.trim().parse().map_err(|_| Error::model(format!("tiktoken.model line {}: bad rank", lineno + 1)))?;
            if rank as usize != decoder.len() {
                return Err(Error::model(format!("tiktoken.model line {}: ranks must be 0, 1, 2, ... in order", lineno + 1)));
            }
            if ranks.insert(bytes.clone(), rank).is_some() {
                return Err(Error::model(format!("tiktoken.model line {}: repeated token", lineno + 1)));
            }
            decoder.push(bytes);
        }
        let num_base = decoder.len();

        let cfg = json::parse(tokenizer_config).map_err(|e| Error::model(format!("tokenizer_config.json: {e}")))?;
        let mut known: HashMap<u32, String> = HashMap::new();
        if let Some(Value::Object(items)) = cfg.get("added_tokens_decoder") {
            for (id, tok) in items {
                let id: u32 = id.parse().map_err(|_| Error::model("tokenizer_config.json: bad added token id"))?;
                let content = tok.get("content").and_then(Value::as_str).ok_or_else(|| Error::model("added token without content"))?;
                known.insert(id, content.to_string());
            }
        }
        let mut special = HashMap::new();
        for id in num_base..num_base + NUM_RESERVED_SPECIAL {
            let name = known.get(&(id as u32)).cloned().unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            special.insert(name.clone(), id as u32);
            decoder.push(name.into_bytes());
        }
        let mut special_sorted: Vec<(String, u32)> = special.iter().map(|(k, v)| (k.clone(), *v)).collect();
        special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        Ok(Tokenizer { ranks, decoder, special, special_sorted, num_base })
    }

    /// The same tokenizer from a Hugging Face `tokenizer.json` (byte-level
    /// BPE): token strings are mapped back to bytes with GPT-2's byte-to-
    /// unicode table and ranked by id, which is exactly Qwen's tiktoken table
    /// (checked for Qwen4: all 248,044 tokens and the 33 control tokens are
    /// identical). Merges are not needed: tiktoken merges by rank.
    pub fn from_hf_json(text: &str) -> Result<Self> {
        let t = json::parse(text).map_err(|e| Error::model(format!("tokenizer.json: {e}")))?;
        let model = t.get("model").ok_or_else(|| Error::model("tokenizer.json has no model"))?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            return Err(Error::model("tokenizer.json: only byte-level BPE is supported"));
        }
        let Some(Value::Object(vocab)) = model.get("vocab") else { return Err(Error::model("tokenizer.json has no vocab")) };
        // GPT-2 byte <-> unicode table
        let mut byte_of: HashMap<char, u8> = HashMap::new();
        let mut n = 0u32;
        for b in 0..=255u32 {
            let printable = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
            let c = if printable {
                b
            } else {
                n += 1;
                255 + n
            };
            byte_of.insert(char::from_u32(c).ok_or_else(|| Error::model("byte table"))?, b as u8);
        }
        let mut by_id: Vec<Option<Vec<u8>>> = vec![None; vocab.len()];
        for (tok, id) in vocab {
            let id = id.as_i64().filter(|&i| i >= 0 && (i as usize) < by_id.len()).ok_or_else(|| Error::model("tokenizer.json: vocab ids are not 0..N"))? as usize;
            let bytes: Option<Vec<u8>> = tok.chars().map(|c| byte_of.get(&c).copied()).collect();
            by_id[id] = Some(bytes.ok_or_else(|| Error::model(format!("tokenizer.json: token {tok:?} is not byte-level")))?);
        }
        let mut tiktoken = String::with_capacity(by_id.len() * 16);
        for (id, b) in by_id.iter().enumerate() {
            let b = b.as_ref().ok_or_else(|| Error::model("tokenizer.json: vocab ids are not 0..N"))?;
            tiktoken.push_str(&base64_encode(b));
            tiktoken.push(' ');
            tiktoken.push_str(&id.to_string());
            tiktoken.push('\n');
        }
        let mut added = Vec::new();
        for a in t.get("added_tokens").and_then(Value::as_array).map(|v| v.as_slice()).unwrap_or(&[]) {
            let id = a.get("id").and_then(Value::as_i64).ok_or_else(|| Error::model("tokenizer.json: added token without id"))?;
            let content = a.get("content").and_then(Value::as_str).ok_or_else(|| Error::model("tokenizer.json: added token without content"))?;
            added.push((id.to_string(), Value::obj([("content", Value::str(content))])));
        }
        let cfg = json::to_string(&Value::obj([("added_tokens_decoder", Value::Object(added))]));
        Self::from_parts(&tiktoken, &cfg)
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn num_base_tokens(&self) -> usize {
        self.num_base
    }

    /// Id of a control token such as `<|im_end|>`.
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special.get(text).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        (id as usize) >= self.num_base && (id as usize) < self.decoder.len()
    }

    /// Encode text. With `allow_special`, control-token text (like
    /// `<|im_end|>`) becomes that control token; without it, it is encoded as
    /// ordinary text. Chat data is always encoded with `allow_special = false`
    /// so a message can't inject control tokens.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special {
            self.encode_ordinary(text, &mut out);
            return out;
        }
        // Split on special-token text (tiktoken: regex alternation of the escaped
        // specials, leftmost match; at one position the longest wins because
        // the alternation is longest-first... tiktoken builds it from a set, so
        // at a given start we prefer the longest special that matches).
        let mut rest = text;
        while !rest.is_empty() {
            let mut found: Option<(usize, &str, u32)> = None;
            for (i, _) in rest.char_indices() {
                if !rest[i..].starts_with('<') {
                    continue;
                }
                if let Some((s, id)) = self.special_sorted.iter().find(|(s, _)| rest[i..].starts_with(s.as_str())) {
                    found = Some((i, s.as_str(), *id));
                    break;
                }
            }
            match found {
                Some((i, s, id)) => {
                    self.encode_ordinary(&rest[..i], &mut out);
                    out.push(id);
                    rest = &rest[i + s.len()..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pre_split(text) {
            let bytes = piece.as_bytes();
            if let Some(&r) = self.ranks.get(bytes) {
                out.push(r);
            } else {
                self.bpe(bytes, out);
            }
        }
    }

    /// tiktoken's byte-pair merge: repeatedly merge the adjacent pair whose
    /// joined bytes have the lowest rank (leftmost on ties). Done with a heap
    /// and a linked list, so a long piece (e.g. a megabyte of one letter)
    /// costs n·log n, not n²; the result is the same as tiktoken's.
    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = piece.len();
        if n == 0 {
            return;
        }
        // part i covers piece[start[i]..start[next[i]]]; parts are merged into their left neighbour
        let start: Vec<usize> = (0..n).collect();
        let mut next: Vec<usize> = (1..=n).collect(); // n = end
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let end_of = |next: &Vec<usize>, i: usize| if next[i] >= n { n } else { start[next[i]] };
        let pair_rank = |next: &Vec<usize>, i: usize| -> Option<u32> {
            let j = next[i];
            if j >= n {
                return None;
            }
            self.ranks.get(&piece[start[i]..end_of(next, j)]).copied()
        };
        // heap of (rank, left part index); stale entries are skipped by re-checking
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
        for i in 0..n {
            if let Some(r) = pair_rank(&next, i) {
                heap.push(Reverse((r, i)));
            }
        }
        while let Some(Reverse((r, i))) = heap.pop() {
            if !alive[i] || pair_rank(&next, i) != Some(r) {
                continue;
            }
            // merge part i with its right neighbour j
            let j = next[i];
            alive[j] = false;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
            }
            if let Some(nr) = pair_rank(&next, i) {
                heap.push(Reverse((nr, i)));
            }
            let p = prev[i];
            if p < n {
                if let Some(pr) = pair_rank(&next, p) {
                    heap.push(Reverse((pr, p)));
                }
            }
        }
        let mut i = 0;
        while i < n {
            let b = &piece[start[i]..end_of(&next, i)];
            // every single byte is in the vocabulary, so this always succeeds
            out.push(self.ranks.get(b).copied().unwrap_or(0));
            i = next[i];
        }
    }

    /// The bytes of one token.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.decoder.get(id as usize).map(|v| v.as_slice()).unwrap_or(b"")
    }

    /// Decode ids to text. Invalid UTF-8 (a token can end mid-character) is
    /// replaced with U+FFFD, like tiktoken's decode.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode, leaving out control tokens.
    pub fn decode_skip_special(&self, ids: &[u32]) -> String {
        let kept: Vec<u32> = ids.iter().copied().filter(|&i| !self.is_special(i)).collect();
        self.decode(&kept)
    }
}

/// Streaming decoder: turns token ids into text pieces as they arrive,
/// holding back bytes that end in the middle of a UTF-8 character.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend_from_slice(tok.token_bytes(id));
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    text.push_str(s);
                    self.pending.clear();
                    return text;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    text.push_str(std::str::from_utf8(&self.pending[..good]).unwrap_or(""));
                    match e.error_len() {
                        // truly invalid bytes: one replacement character, then keep going
                        Some(bad) => {
                            text.push('\u{FFFD}');
                            self.pending.drain(..good + bad);
                        }
                        // an unfinished character at the end: keep it for the next token
                        None => {
                            self.pending.drain(..good);
                            return text;
                        }
                    }
                }
            }
        }
    }
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

// ---------------------------------------------------------------- pre-split

#[derive(Clone, Copy, PartialEq, Eq)]
struct Cls(u8);
impl Cls {
    const L: u8 = 1;
    const M: u8 = 2;
    const N: u8 = 4;
    const S: u8 = 8; // \s (Unicode White_Space)
    fn l(self) -> bool {
        self.0 & Self::L != 0
    }
    fn m(self) -> bool {
        self.0 & Self::M != 0
    }
    fn n(self) -> bool {
        self.0 & Self::N != 0
    }
    fn s(self) -> bool {
        self.0 & Self::S != 0
    }
}

struct Tables {
    l: Vec<(u32, u32)>,
    m: Vec<(u32, u32)>,
    n: Vec<(u32, u32)>,
    s: Vec<(u32, u32)>,
}

fn class_ranges(pattern: &str) -> Vec<(u32, u32)> {
    use regex_syntax::hir::{Class, HirKind};
    let hir = regex_syntax::Parser::new().parse(pattern).expect("built-in pattern parses");
    match hir.kind() {
        HirKind::Class(Class::Unicode(c)) => c.ranges().iter().map(|r| (r.start() as u32, r.end() as u32)).collect(),
        _ => panic!("pattern {pattern} is not a Unicode class"),
    }
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        l: class_ranges(r"\p{L}"),
        m: class_ranges(r"\p{M}"),
        n: class_ranges(r"\p{N}"),
        s: class_ranges(r"\s"),
    })
}

fn in_ranges(r: &[(u32, u32)], c: u32) -> bool {
    r.binary_search_by(|&(a, b)| {
        if c < a {
            std::cmp::Ordering::Greater
        } else if c > b {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

fn classify(c: char) -> Cls {
    let u = c as u32;
    if u < 0x80 {
        let b = u as u8;
        let mut k = 0;
        if b.is_ascii_alphabetic() {
            k |= Cls::L;
        }
        if b.is_ascii_digit() {
            k |= Cls::N;
        }
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
            k |= Cls::S;
        }
        return Cls(k);
    }
    let t = tables();
    let mut k = 0;
    if in_ranges(&t.l, u) {
        k |= Cls::L;
    }
    if in_ranges(&t.m, u) {
        k |= Cls::M;
    }
    if in_ranges(&t.n, u) {
        k |= Cls::N;
    }
    if in_ranges(&t.s, u) {
        k |= Cls::S;
    }
    Cls(k)
}

fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Case-insensitive match of an ASCII letter, as the regex engine's simple
/// case folding does (`s` also matches U+017F LATIN SMALL LETTER LONG S, and
/// `k` would match U+212A KELVIN SIGN, which none of our suffixes use).
fn ci_eq(c: char, lower: char) -> bool {
    c.to_ascii_lowercase() == lower || (lower == 's' && c == '\u{17F}')
}

/// Split text into pre-tokens following the pattern in the module docs.
pub fn pre_split(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let cls: Vec<Cls> = chars.iter().map(|&(_, c)| classify(c)).collect();
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match_at(&chars, &cls, i);
        debug_assert!(end > i);
        out.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    out
}

/// End (exclusive, in chars) of the pre-token starting at `i`.
fn match_at(chars: &[(usize, char)], cls: &[Cls], i: usize) -> usize {
    let n = chars.len();
    let c = |k: usize| chars[k].1;

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c(i) == '\'' && i + 1 < n {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let len = suffix.len();
            if i + 1 + len <= n && suffix.chars().enumerate().all(|(k, sc)| ci_eq(c(i + 1 + k), sc)) {
                return i + 1 + len;
            }
        }
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    let lm = |k: usize| k < n && (cls[k].l() || cls[k].m());
    {
        let opt_ok = !is_nl(c(i)) && !cls[i].l() && !cls[i].n();
        if opt_ok && lm(i + 1) {
            let mut j = i + 1;
            while lm(j) {
                j += 1;
            }
            return j;
        }
        if lm(i) {
            let mut j = i;
            while lm(j) {
                j += 1;
            }
            return j;
        }
    }

    // 3. \p{N}
    if cls[i].n() {
        return i + 1;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let punct = |k: usize| k < n && !cls[k].s() && !cls[k].l() && !cls[k].m() && !cls[k].n();
    {
        let start = if c(i) == ' ' && punct(i + 1) {
            Some(i + 1)
        } else if punct(i) {
            Some(i)
        } else {
            None
        };
        if let Some(s) = start {
            let mut j = s;
            while punct(j) {
                j += 1;
            }
            while j < n && is_nl(c(j)) {
                j += 1;
            }
            return j;
        }
    }

    // Whitespace run [i, ws_end)
    let mut ws_end = i;
    while ws_end < n && cls[ws_end].s() {
        ws_end += 1;
    }
    if ws_end > i {
        // 5. \s*[\r\n]+ : ends just after the last newline in the run
        if let Some(last_nl) = (i..ws_end).rev().find(|&k| is_nl(c(k))) {
            return last_nl + 1;
        }
        // 6. \s+(?!\S)
        if ws_end == n {
            return ws_end;
        }
        if ws_end - i >= 2 {
            return ws_end - 1;
        }
        // 7. \s+
        return ws_end;
    }

    // Unreachable for real text (every character is in one of the classes
    // above); make progress anyway.
    i + 1
}

// ---------------------------------------------------------------- base64

fn base64_encode(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[((v >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[test]
fn base64_round_trip() {
    for n in 0..20usize {
        let b: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        assert_eq!(base64_decode(&base64_encode(&b)).as_deref(), Some(&b[..]));
    }
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let s = s.trim().as_bytes();
    if s.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    for chunk in s.chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 {
            return None;
        }
        let mut v = 0u32;
        for (k, &c) in chunk.iter().enumerate() {
            let d = if k >= 4 - pad { 0 } else { val(c)? };
            v = (v << 6) | d;
        }
        out.push((v >> 16) as u8);
        if pad < 2 {
            out.push((v >> 8) as u8);
        }
        if pad < 1 {
            out.push(v as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_pieces_are_fast() {
        // tiny vocabulary: single bytes plus "aa", "aaaa"
        let mut lines = Vec::new();
        for b in 0..=255u8 {
            let enc = {
                const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                let v = [b];
                let n = ((v[0] as u32) << 16) as u32;
                format!("{}{}==", T[(n >> 18) as usize & 63] as char, T[(n >> 12) as usize & 63] as char)
            };
            lines.push(format!("{enc} {b}"));
        }
        lines.push("YWE= 256".into());
        lines.push("YWFhYQ== 257".into());
        let tok = Tokenizer::from_parts(&lines.join("\n"), "{}").unwrap();
        let t = std::time::Instant::now();
        let ids = tok.encode(&"a".repeat(200_000), false);
        assert!(t.elapsed().as_secs_f64() < 5.0);
        assert_eq!(ids.len(), 50_000);
        assert!(ids.iter().all(|&i| i == 257));
        assert_eq!(tok.encode("aaaaaaa", false), vec![257, 256, 97]);
    }

    #[test]
    fn base64() {
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVs").unwrap(), b"hel");
        assert!(base64_decode("a").is_none());
    }

    #[test]
    fn splits_like_the_pattern() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("I'm here", &["I", "'m", " here"]),
            ("IT'S", &["IT", "'S"]),
            ("a  b", &["a", " ", " b"]),
            ("a\n\nb", &["a", "\n\n", "b"]),
            ("x   ", &["x", "   "]),
            ("12345", &["1", "2", "3", "4", "5"]),
            ("hi!!! ok", &["hi", "!!!", " ok"]),
            (" !\n\nz", &[" !\n\n", "z"]),
            ("a \n b", &["a", " \n", " b"]),
            ("\tfoo", &["\tfoo"]),
            ("  \tfoo", &["  ", "\tfoo"]),
        ];
        for (text, want) in cases {
            assert_eq!(pre_split(text), *want, "{text:?}");
        }
    }
}
