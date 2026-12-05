//! Qwen4's chat format, ported from the model repo's `encoding_qwen4.py`
//! (the reference implementation Qwen ships with the weights).
//!
//! A conversation becomes a list of segments. Protocol scaffolding
//! (`<|im_start|>user\n`, `<think>`, ...) is tokenized with control tokens
//! allowed; everything that comes from the caller (message text, tool
//! schemas, tool arguments) is tokenized with them NOT allowed, so a message
//! can never inject a control token.
//!
//! Reasoning effort: the model supports exactly `xhigh`, `high`, `low` and
//! `off`. The effort is told to the model in a first system turn ("Reasoning
//! effort is set to high."). With `off`, the assistant turn starts with an
//! empty think block. Other names (e.g. "medium") are refused with an error
//! that lists the supported ones, rather than silently mapped.

use crate::error::{Error, Result};
use crate::json::{self, Value};
use crate::tokenizer::Tokenizer;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub const ALL: [ReasoningEffort; 4] = [ReasoningEffort::XHigh, ReasoningEffort::High, ReasoningEffort::Low, ReasoningEffort::Off];

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "xhigh" => ReasoningEffort::XHigh,
            "high" => ReasoningEffort::High,
            "low" => ReasoningEffort::Low,
            "off" => ReasoningEffort::Off,
            other => {
                return Err(Error::invalid(format!(
                    "unsupported reasoning_effort {other:?}: Qwen4 supports \"xhigh\", \"high\", \"low\" and \"off\""
                )));
            }
        })
    }

    /// Combine the two switches the way Qwen's encoder does
    /// (THINKING_MAPPING). Conflicting settings are an error.
    pub fn resolve(enable_thinking: Option<bool>, effort: Option<ReasoningEffort>) -> Result<Self> {
        use ReasoningEffort::*;
        match (enable_thinking, effort) {
            (None, None) => Ok(High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) | (Some(false), Some(Off)) => Ok(Off),
            (Some(true), None) => Ok(High),
            (Some(true), Some(e)) if e != Off => Ok(e),
            (t, e) => Err(Error::invalid(format!(
                "conflicting thinking settings: enable_thinking={} reasoning_effort={}",
                t.map(|b| if b { "true" } else { "false" }).unwrap_or("none"),
                e.map(|e| e.as_str()).unwrap_or("none")
            ))),
        }
    }

    pub fn thinking(self) -> bool {
        self != ReasoningEffort::Off
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub text: String,
    /// true = protocol scaffolding (control tokens recognized); false = data.
    pub allow_special: bool,
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Keep the reasoning of earlier assistant turns (Qwen's default: true).
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions { add_generation_prompt: true, enable_thinking: None, reasoning_effort: None, preserve_thinking: true }
    }
}

const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

/// Render a conversation to segments. `messages` and `tools` are the
/// OpenAI-style JSON values the caller sent.
pub fn encode(messages: &[Value], tools: Option<&[Value]>, opts: &ChatOptions) -> Result<(Vec<Segment>, ReasoningEffort)> {
    let effort = ReasoningEffort::resolve(opts.enable_thinking, opts.reasoning_effort)?;
    let mut msgs = normalize_messages(messages, opts.preserve_thinking)?;
    let tools_norm = normalize_tools(tools)?;
    let mut segs = Vec::new();

    msgs.insert(0, Value::obj([("role", Value::str("system")), ("content", Value::str(format!("Reasoning effort is set to {}.", effort.as_str())))]));
    // Tools go in the first system turn (there always is one: the effort line).
    let tools_target = if tools_norm.is_empty() { None } else { Some(0) };

    for (i, m) in msgs.iter().enumerate() {
        match m.get("role").and_then(Value::as_str).unwrap_or("") {
            "system" => render_system(&mut segs, m, if Some(i) == tools_target { Some(&tools_norm) } else { None })?,
            "user" => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_content(&mut segs, m.get("content"))?;
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "assistant" => render_assistant(&mut segs, m)?,
            "tool" => {
                sp(&mut segs, &format!("{IM_START}tool\n"));
                render_content(&mut segs, m.get("content"))?;
                sp(&mut segs, &format!("\n{IM_END}\n"));
            }
            other => return Err(Error::invalid(format!("unsupported message role {other:?}"))),
        }
    }
    if opts.add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == ReasoningEffort::Off {
            sp(&mut segs, THINK_C);
        }
    }
    Ok((segs, effort))
}

/// Segments -> token ids.
pub fn to_tokens(tok: &Tokenizer, segs: &[Segment]) -> Vec<u32> {
    let mut ids = Vec::new();
    for s in segs {
        if !s.text.is_empty() {
            ids.extend(tok.encode(&s.text, s.allow_special));
        }
    }
    ids
}

/// The rendered text (for logs and debugging only: tokenizing this string
/// would NOT give the same ids, because data segments never become control
/// tokens).
pub fn to_string(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect()
}

fn sp(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), allow_special: true });
    }
}
fn dt(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), allow_special: false });
    }
}

fn normalize_messages(messages: &[Value], preserve_thinking: bool) -> Result<Vec<Value>> {
    let mut msgs: Vec<Value> = messages.to_vec();
    for m in msgs.iter_mut() {
        if m.as_object().is_none() {
            return Err(Error::invalid("each message must be an object"));
        }
        let role = m.get("role").and_then(Value::as_str).unwrap_or("").to_string();
        if role == "developer" {
            m.set("role", Value::str("system"));
        } else if !SUPPORTED_ROLES.contains(&role.as_str()) {
            return Err(Error::invalid(format!("unsupported message role {role:?}, expected system, user, assistant or tool")));
        }
        if m.get("reasoning_content").is_none() {
            if let Some(r) = m.remove("reasoning") {
                m.set("reasoning_content", r);
            }
        }
    }
    if !preserve_thinking {
        if let Some(last_user) = msgs.iter().rposition(|m| m.get("role").and_then(Value::as_str) == Some("user")) {
            for m in msgs.iter_mut().take(last_user) {
                if m.get("role").and_then(Value::as_str) == Some("assistant") {
                    m.set("reasoning_content", Value::Array(vec![]));
                }
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

/// Reorder each run of tool results to the order of the preceding
/// assistant's tool_calls, matched by id (only when every result in the run
/// matches; otherwise the run keeps its order).
fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::new();
    let mut id_index: Vec<(String, usize, Option<Value>)> = Vec::new();
    let mut id_pos: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            id_index.clear();
            id_pos.clear();
            if let Some(calls) = messages[i].get("tool_calls").and_then(Value::as_array) {
                for (pos, tc) in calls.iter().enumerate() {
                    if tc.as_object().is_none() {
                        continue;
                    }
                    let Some(id) = tc.get("id").filter(|v| !v.is_null()) else { continue };
                    let key = value_str(id);
                    if id_pos.contains_key(&key) {
                        continue;
                    }
                    id_pos.insert(key.clone(), id_index.len());
                    let name = match tc.get("function") {
                        Some(f) if f.as_object().is_some() => f.get("name").cloned(),
                        _ => tc.get("name").cloned(),
                    };
                    id_index.push((key, pos + 1, name));
                }
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Value, Option<Value>)> = Vec::new();
        let mut unresolved = false;
        let mut off = 0;
        while i < messages.len() && messages[i].get("role").and_then(Value::as_str) == Some("tool") {
            let tm = messages[i].clone();
            let cid = tm.get("tool_call_id").or_else(|| tm.get("id")).filter(|v| !v.is_null()).map(value_str);
            let matched = cid.and_then(|c| id_pos.get(&c).map(|&i| id_index[i].clone()));
            match matched {
                None => {
                    unresolved = true;
                    run.push((None, off, tm, None));
                }
                Some((_, pos, name)) => run.push((Some(pos), off, tm, name)),
            }
            off += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|t| t.2));
        } else {
            run.sort_by_key(|t| (t.0, t.1));
            for (_, _, mut tm, name) in run {
                if let Some(name) = name.filter(|n| !n.is_null()) {
                    tm.set("tool", name.clone());
                    if tm.get("name").is_some() {
                        tm.set("name", name);
                    }
                }
                out.push(tm);
            }
        }
    }
    out
}

/// Python's `str(value)` for ids (ids are usually strings or ints).
fn value_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => json::dumps_python(other),
    }
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(tools) = tools else { return Ok(vec![]) };
    let mut out = Vec::new();
    for t in tools {
        if t.as_object().is_none() {
            return Err(Error::invalid("each tool must be an object"));
        }
        if t.get("type").and_then(Value::as_str) == Some("function") && t.get("function").is_some() {
            out.push(t.clone());
        } else if let Some(f) = t.get("function") {
            out.push(Value::obj([("type", Value::str("function")), ("function", f.clone())]));
        } else {
            out.push(Value::obj([("type", Value::str("function")), ("function", t.clone())]));
        }
    }
    Ok(out)
}

fn render_system(segs: &mut Vec<Segment>, m: &Value, tools: Option<&Vec<Value>>) -> Result<()> {
    sp(segs, &format!("{IM_START}system\n"));
    let mut content = Vec::new();
    render_content(&mut content, m.get("content"))?;
    let has_text = content.iter().any(|s| !s.text.is_empty());
    segs.extend(content);
    if let Some(tools) = tools {
        if has_text {
            sp(segs, "\n\n");
        }
        sp(
            segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            dt(segs, &json::dumps_python(t));
            sp(segs, "\n");
        }
        sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp(segs, &format!("{TOOL_CALL_O}\n"));
        dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        sp(segs, TOOL_CALL_C);
    }
    sp(segs, &format!("{IM_END}\n"));
    Ok(())
}

fn render_content(segs: &mut Vec<Segment>, content: Option<&Value>) -> Result<()> {
    match content {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) => {
            dt(segs, s);
            Ok(())
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                match part {
                    Value::String(s) => dt(segs, s),
                    Value::Object(_) => match part.get("type").and_then(Value::as_str) {
                        Some("text") => dt(segs, part.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some(t @ ("image" | "image_url" | "video" | "video_url" | "audio" | "audio_url")) => {
                            return Err(Error::invalid(format!(
                                "content part type {t:?} is not supported: this engine runs Qwen4's text model only"
                            )));
                        }
                        other => return Err(Error::invalid(format!("unsupported content part type {other:?}"))),
                    },
                    _ => return Err(Error::invalid("unsupported content part")),
                }
            }
            Ok(())
        }
        Some(other) => {
            dt(segs, &as_text(other));
            Ok(())
        }
    }
}

fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => json::dumps_python(other),
    }
}

fn reasoning_to_text(r: Option<&Value>) -> String {
    match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Value::String(s) => s.clone(),
                Value::Object(_) if matches!(p.get("type"), None | Some(Value::Null)) || p.get("type").and_then(Value::as_str) == Some("text") => {
                    p.get("text").and_then(Value::as_str).unwrap_or("").to_string()
                }
                other => as_text(other),
            })
            .collect(),
        Some(other) => as_text(other),
    }
}

/// Python's str.strip()/lstrip()/rstrip() with no argument strip Unicode
/// whitespace (str.isspace()), which is close to char::is_whitespace but
/// also counts the separators U+001C..U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn render_assistant(segs: &mut Vec<Segment>, m: &Value) -> Result<()> {
    sp(segs, &format!("{IM_START}assistant\n"));
    let mut content = Vec::new();
    render_content(&mut content, m.get("content"))?;
    // Trim the outer whitespace of the content's data text (first and last
    // non-empty data segments), as the reference does.
    for s in content.iter_mut() {
        if s.text.is_empty() {
            continue;
        }
        if s.allow_special {
            break;
        }
        s.text = s.text.trim_start_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    for s in content.iter_mut().rev() {
        if s.text.is_empty() {
            continue;
        }
        if s.allow_special {
            break;
        }
        s.text = s.text.trim_end_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    let reasoning = reasoning_to_text(m.get("reasoning_content"));
    let reasoning = reasoning.trim_matches(py_space);
    sp(segs, THINK_O);
    dt(segs, reasoning);
    sp(segs, THINK_C);
    segs.extend(content.into_iter().filter(|s| !s.text.is_empty()));
    if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
        for tc in calls {
            tool_call_segments(segs, tc)?;
        }
    }
    sp(segs, IM_END);
    sp(segs, "\n");
    Ok(())
}

fn tool_call_segments(segs: &mut Vec<Segment>, tc: &Value) -> Result<()> {
    let (name, args) = match tc.get("function") {
        Some(f) if f.as_object().is_some() => (f.get("name").cloned(), f.get("arguments").cloned()),
        _ => (tc.get("name").cloned(), tc.get("arguments").cloned()),
    };
    let name = match name {
        Some(Value::String(s)) => s,
        None => String::new(),
        Some(other) => as_text(&other),
    };
    let pairs = normalize_arguments(args)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in pairs {
        body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
    }
    body.push_str("</function>\n");
    sp(segs, &format!("{TOOL_CALL_O}\n"));
    dt(segs, &body);
    sp(segs, TOOL_CALL_C);
    Ok(())
}

fn normalize_arguments(args: Option<Value>) -> Result<Vec<(String, Value)>> {
    let args = match args {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => {
            let t = s.trim_matches(py_space);
            if t.is_empty() {
                return Ok(vec![]);
            }
            json::parse(t).map_err(|_| Error::invalid(format!("tool arguments are not valid JSON: {s:?}")))?
        }
        Some(v) => v,
    };
    match args {
        Value::Object(items) => Ok(items),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for it in items {
                match it {
                    Value::Object(kv) => pairs.extend(kv),
                    other => return Err(Error::invalid(format!("list argument element must be an object, got {}", json::to_string(&other)))),
                }
            }
            Ok(pairs)
        }
        other => Err(Error::invalid(format!("unsupported tool arguments: {}", json::to_string(&other)))),
    }
}

// ---------------------------------------------------------------- parsing output

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// Arguments as a JSON object (values parsed as JSON where possible, else strings).
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Parse generated token ids (an assistant body, starting with the `<think>`
/// the prompt pre-filled if thinking was on) into reasoning, content and tool
/// calls. Port of `parse_assistant_response_ids`. Incomplete blocks (no
/// `</think>`, a `<tool_call>` without its close) are reported as content
/// rather than failing the whole request.
pub fn parse_response(tok: &Tokenizer, ids: &[u32]) -> ParsedResponse {
    let id = |t: &str| tok.special_id(t).unwrap_or(u32::MAX);
    let (think_o, think_c, tc_o, tc_c, im_end) = (id(THINK_O), id(THINK_C), id(TOOL_CALL_O), id(TOOL_CALL_C), id(IM_END));
    let ids: Vec<u32> = match ids.iter().position(|&t| t == im_end) {
        Some(p) => ids[..p].to_vec(),
        None => ids.to_vec(),
    };
    let decode = |a: usize, b: usize| tok.decode(&ids[a..b]);
    let mut out = ParsedResponse::default();
    let mut start = 0;
    if ids.first() == Some(&think_o) {
        match ids[1..].iter().position(|&t| t == think_c) {
            Some(p) => {
                let close = p + 1;
                out.reasoning_content = Some(decode(1, close));
                start = close + 1;
            }
            None => {
                // stopped while still thinking
                out.reasoning_content = Some(decode(1, ids.len()));
                return out;
            }
        }
    }
    let first = (start..ids.len()).find(|&i| ids[i] == tc_o).unwrap_or(ids.len());
    let prefix = decode(start, first);
    out.content = if prefix.is_empty() { None } else { Some(prefix) };
    let mut pos = first;
    while pos < ids.len() {
        let Some(close) = (pos + 1..ids.len()).find(|&i| ids[i] == tc_c) else {
            // unfinished tool call: keep its text as content
            let rest = decode(pos, ids.len());
            out.content = Some(out.content.take().unwrap_or_default() + &rest);
            break;
        };
        let inner = decode(pos + 1, close);
        match parse_tool_call(&inner) {
            Some(tc) => out.tool_calls.push(tc),
            None => {
                let rest = decode(pos, close + 1);
                out.content = Some(out.content.take().unwrap_or_default() + &rest);
            }
        }
        pos = (close + 1..ids.len()).find(|&i| ids[i] == tc_o).unwrap_or(ids.len());
    }
    out
}

/// `\r?\n<function=NAME>\r?\nBODY</function>\r?\n` between the tool-call tokens.
fn parse_tool_call(inner: &str) -> Option<ToolCall> {
    let s = inner.strip_prefix("\r\n").or_else(|| inner.strip_prefix('\n'))?;
    let s = s.strip_prefix("<function=")?;
    // name: shortest match up to ">\n" or ">\r\n" such that the rest parses
    let (name, rest) = {
        let mut found = None;
        for (i, _) in s.match_indices('>') {
            let after = &s[i + 1..];
            if let Some(r) = after.strip_prefix("\r\n").or_else(|| after.strip_prefix('\n')) {
                found = Some((&s[..i], r));
                break;
            }
        }
        found?
    };
    let body_end = rest.rfind("</function>")?;
    let tail = &rest[body_end + "</function>".len()..];
    if tail != "\n" && tail != "\r\n" {
        return None;
    }
    let body = &rest[..body_end];
    let mut args: Vec<(String, Value)> = Vec::new();
    // (?:^|\r?\n)<parameter=KEY>\r?\nVALUE\r?\n</parameter>, non-greedy, scanning left to right
    let mut i = 0;
    while let Some(off) = body[i..].find("<parameter=") {
        let at = i + off;
        let ok_start = at == 0 || body[..at].ends_with('\n');
        if !ok_start {
            i = at + 1;
            continue;
        }
        let after = &body[at + "<parameter=".len()..];
        let Some(gt) = after.find('>') else { break };
        let key = &after[..gt];
        let rest = &after[gt + 1..];
        let Some(rest) = rest.strip_prefix("\r\n").or_else(|| rest.strip_prefix('\n')) else {
            i = at + 1;
            continue;
        };
        let Some(endp) = rest.find("</parameter>") else { break };
        let mut value = &rest[..endp];
        value = value.strip_suffix("\r\n").or_else(|| value.strip_suffix('\n')).unwrap_or(value);
        let v = json::parse(value).unwrap_or_else(|_| Value::str(value));
        if let Some(slot) = args.iter_mut().find(|(k, _)| k == key) {
            slot.1 = v;
        } else {
            args.push((key.to_string(), v));
        }
        let consumed = (rest.as_ptr() as usize - body.as_ptr() as usize) + endp + "</parameter>".len();
        i = consumed;
    }
    Some(ToolCall { name: name.to_string(), arguments: Value::Object(args) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_mapping() {
        use ReasoningEffort::*;
        assert_eq!(ReasoningEffort::resolve(None, None).unwrap(), High);
        assert_eq!(ReasoningEffort::resolve(Some(false), None).unwrap(), Off);
        assert_eq!(ReasoningEffort::resolve(Some(true), Some(Low)).unwrap(), Low);
        assert!(ReasoningEffort::resolve(Some(false), Some(High)).is_err());
        assert!(ReasoningEffort::resolve(Some(true), Some(Off)).is_err());
        assert!(ReasoningEffort::parse("medium").is_err());
    }

    #[test]
    fn renders_like_the_reference() {
        let msgs = vec![Value::obj([("role", Value::str("user")), ("content", Value::str("Hi <think>"))])];
        let (segs, effort) = encode(&msgs, None, &ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() }).unwrap();
        assert_eq!(effort, ReasoningEffort::Off);
        assert_eq!(
            to_string(&segs),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi <think><|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        // the user's "<think>" is data, not a control token
        assert!(segs.iter().any(|s| s.text == "Hi <think>" && !s.allow_special));
    }

    #[test]
    fn tool_call_parsing() {
        let tc = parse_tool_call("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n").unwrap();
        assert_eq!(tc.name, "get_weather");
        assert_eq!(json::to_string(&tc.arguments), "{\"city\":\"Paris\",\"days\":3}");
    }
}
