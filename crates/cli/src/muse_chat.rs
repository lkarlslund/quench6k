//! Muse Glimmer 1.5 chat format: requests rendered by the checkpoint's `chat_template.jinja` (through
//! [`crate::chat::Chat`], with the request's key order kept), and the model's output ids parsed back
//! into reasoning, content and tool calls.
//!
//! A turn is a run of messages, each addressed to a recipient:
//!
//! ```text
//! <|start|>assistant to=self<|message|>reasoning<|eom|>
//! <|start|>assistant to=commentary<|message|>an update before tool calls<|eom|>
//! <|start|>assistant to=get_weather<|message|><atem:function_calls>
//! <atem:invoke name="get_weather">
//! <atem:parameter name="city">Oslo</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eot|>
//! ```
//!
//! The prompt ends with `<|start|>assistant`, so the output opens with its first header (` to=self`).
//! `<|eom|>` closes a message and the turn goes on; `<|eot|>` (and `<|end_of_text|>`) end the turn.
//! Recipients: `self` is reasoning, `user` and `commentary` are content, `developer` is dropped, any
//! other is a tool (one call per message; parallel calls are consecutive messages).
//!
//! The server reads output as text with plain tags ([`MuseState`]): reasoning as `<think>..</think>`
//! (one block per `self` message), a tool message as `<tool_call>\n..ATEM..\n</tool_call>`, content as
//! its text. Messages are segmented by their headers, so a reasoning block the model leaves open before
//! a tool header (a known defect) does not swallow the call.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use minijinja::value::{Enumerator, Object, ObjectRepr, Value as JValue};
use serde_json::{Value, json};

use crate::mistral5_chat::pyjson::{self, Json};

/// The template's reasoning efforts (system prompt "Reasoning strength: 8/32/256/512").
pub const EFFORTS: [&str; 4] = ["low", "medium", "high", "xhigh"];

/// Appended to the generation prompt `<|start|>assistant` to turn thinking off: an empty, closed
/// reasoning message, then the next message's header.
pub const THINKING_OFF: &str = " to=self<|message|><|eom|><|start|>assistant";

/// A request's reasoning setting in the template's terms: the effort (None: the template's default,
/// xhigh) and whether thinking is off. `none`, `minimal` and `off` turn thinking off, `max` is xhigh;
/// thinking off (`enable_thinking: false`) wins over an effort and renders at low.
pub fn effort(effort: Option<&str>, thinking: Option<bool>) -> Result<(Option<&'static str>, bool), String> {
    let mapped = match effort {
        None => None,
        Some("none" | "minimal" | "off") => return Ok((Some("low"), true)),
        Some("max") => Some("xhigh"),
        Some(e) => match EFFORTS.iter().find(|&&x| x == e) {
            Some(&x) => Some(x),
            None => return Err(format!("reasoning_effort {e:?}: use none, minimal, low, medium, high, xhigh or max")),
        },
    };
    if thinking == Some(false) {
        return Ok((Some("low"), true));
    }
    Ok((mapped, false))
}

// ---------------------------------------------------------------------------------------------------------
// Template values with the request's key order.

/// A JSON object as a template mapping that iterates its keys in the request's order (Python dicts do;
/// minijinja's own maps without its preserve_order feature sort them).
#[derive(Debug)]
struct Ordered(Vec<(String, JValue)>);

impl Object for Ordered {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &JValue) -> Option<JValue> {
        let k = key.as_str()?;
        self.0.iter().find(|(name, _)| name == k).map(|(_, v)| v.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.0.iter().map(|(k, _)| JValue::from(k.as_str())).collect())
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }
}

/// A template context: the variables in order.
pub fn context(vars: Vec<(String, JValue)>) -> JValue {
    JValue::from_object(Ordered(vars))
}

/// `v` as a template value (objects keep their key order; integers beyond i64 become u64, i128 or a
/// float).
pub fn template_value(v: &Json) -> JValue {
    match v {
        Json::Null => JValue::from(()),
        Json::Bool(b) => JValue::from(*b),
        Json::Int(s) => {
            if let Ok(i) = s.parse::<i64>() {
                JValue::from(i)
            } else if let Ok(u) = s.parse::<u64>() {
                JValue::from(u)
            } else if let Ok(i) = s.parse::<i128>() {
                JValue::from(i)
            } else {
                JValue::from(s.parse::<f64>().unwrap_or(f64::NAN))
            }
        }
        Json::Float(f) => JValue::from(*f),
        Json::Str(s) => JValue::from(s.as_str()),
        Json::Array(a) => JValue::from(a.iter().map(template_value).collect::<Vec<_>>()),
        Json::Object(o) => JValue::from_object(Ordered(o.iter().map(|(k, v)| (k.clone(), template_value(v))).collect())),
    }
}

/// A template value as JSON (mappings in their iteration order), for `tojson`.
pub fn value_json(v: &JValue) -> Result<Json, minijinja::Error> {
    use minijinja::value::ValueKind;
    let bad = |what: &str| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, format!("tojson: {what}"));
    Ok(match v.kind() {
        ValueKind::Undefined | ValueKind::None => Json::Null,
        ValueKind::Bool => Json::Bool(v.is_true()),
        ValueKind::Number => {
            if v.is_integer() {
                Json::Int(v.to_string())
            } else {
                Json::Float(f64::try_from(v.clone()).map_err(|_| bad("number"))?)
            }
        }
        ValueKind::String => Json::Str(v.as_str().unwrap_or_default().to_string()),
        ValueKind::Seq | ValueKind::Iterable => {
            Json::Array(v.try_iter()?.map(|x| value_json(&x)).collect::<Result<Vec<_>, _>>()?)
        }
        ValueKind::Map => {
            let mut out = Vec::new();
            for k in v.try_iter()? {
                let item = v.get_item(&k)?;
                let key = match k.as_str() {
                    Some(s) => s.to_string(),
                    None => k.to_string(),
                };
                out.push((key, value_json(&item)?));
            }
            Json::Object(out)
        }
        _ => return Err(bad("unsupported value")),
    })
}

/// The template's variables for a chat request (`body`: the request as sent): the request's
/// `chat_template_kwargs` (as vLLM passes them), its messages (tool-call arguments sent as JSON text
/// parsed into mappings, as the template needs), tools, a `json_schema` response format, the effort, the
/// BOS token and the generation prompt.
pub fn template_vars(body: &Json, effort: Option<&str>, bos: &str) -> Result<Vec<(String, JValue)>> {
    let mut vars: Vec<(String, JValue)> = Vec::new();
    let set = |vars: &mut Vec<(String, JValue)>, k: &str, v: JValue| {
        vars.retain(|(name, _)| name != k);
        vars.push((k.to_string(), v));
    };
    if let Some(Json::Object(kw)) = body.get("chat_template_kwargs") {
        for (k, v) in kw {
            // The server maps efforts and thinking itself.
            if !matches!(k.as_str(), "reasoning_effort" | "enable_thinking" | "messages" | "tools" | "add_generation_prompt") {
                set(&mut vars, k, template_value(v));
            }
        }
    }
    let messages = body.get("messages").and_then(Json::as_array).ok_or_else(|| anyhow!("messages must be an array"))?;
    let messages: Vec<Json> = messages.iter().map(with_parsed_arguments).collect();
    set(&mut vars, "messages", template_value(&Json::Array(messages)));
    if let Some(tools) = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
        set(&mut vars, "tools", template_value(tools));
    }
    if let Some(rf) = body.get("response_format").filter(|r| r.get("type").and_then(Json::as_str) == Some("json_schema")) {
        set(&mut vars, "response_format", template_value(rf));
    }
    if let Some(e) = effort {
        set(&mut vars, "reasoning_effort", JValue::from(e));
    }
    set(&mut vars, "bos_token", JValue::from(bos));
    set(&mut vars, "add_generation_prompt", JValue::from(true));
    Ok(vars)
}

/// A message with each tool call's `function.arguments` parsed when sent as JSON text (key order kept).
fn with_parsed_arguments(m: &Json) -> Json {
    let Json::Object(fields) = m else { return m.clone() };
    let fields = fields
        .iter()
        .map(|(k, v)| {
            if k != "tool_calls" {
                return (k.clone(), v.clone());
            }
            let calls = match v {
                Json::Array(calls) => Json::Array(calls.iter().map(parse_call_arguments).collect()),
                other => other.clone(),
            };
            (k.clone(), calls)
        })
        .collect();
    Json::Object(fields)
}

fn parse_call_arguments(call: &Json) -> Json {
    let Json::Object(c) = call else { return call.clone() };
    Json::Object(
        c.iter()
            .map(|(k, v)| match (k.as_str(), v) {
                ("function", Json::Object(f)) => (
                    k.clone(),
                    Json::Object(
                        f.iter()
                            .map(|(fk, fv)| match (fk.as_str(), fv) {
                                ("arguments", Json::Str(text)) => (fk.clone(), pyjson::parse(text).unwrap_or_else(|_| fv.clone())),
                                _ => (fk.clone(), fv.clone()),
                            })
                            .collect(),
                    ),
                ),
                _ => (k.clone(), v.clone()),
            })
            .collect(),
    )
}

/// `time.strftime(fmt)` in local time (the template's `strftime_now`, as transformers defines it).
pub fn strftime_now(fmt: &str) -> String {
    let fmt = match std::ffi::CString::new(fmt) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    // SAFETY: localtime_r and strftime write only into the buffers given; the format is NUL-terminated.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            return String::new();
        }
        let mut buf = vec![0u8; 256];
        let n = libc::strftime(buf.as_mut_ptr().cast(), buf.len(), fmt.as_ptr(), &tm);
        buf.truncate(n);
        String::from_utf8_lossy(&buf).into_owned()
    }
}

// ---------------------------------------------------------------------------------------------------------
// Output: ids to text with plain tags.

/// Ids of the format's control tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ids {
    pub start: i32,
    pub message: i32,
    pub eom: i32,
    pub eot: i32,
    pub end: i32,
}

/// What a message's body is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Mode {
    /// In a header (before its `<|message|>`): the output starts in one.
    #[default]
    Header,
    Reasoning,
    Content,
    Tool,
    /// `developer` messages and the like: not shown.
    Dropped,
}

/// Where an output stands: in a header (its text so far) or a message body (text held back that may be
/// the start of a header written without `<|start|>`), and whether a header could start right at the
/// held-back text (nothing of the body shown yet, or what was shown ends with white space).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseState {
    mode: Mode,
    header: String,
    pending: String,
    at_word: bool,
}

impl Default for MuseState {
    fn default() -> Self {
        Self { mode: Mode::Header, header: String::new(), pending: String::new(), at_word: true }
    }
}

/// A recipient name's characters.
fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | ':')
}

/// Whether `h` can still grow into a message header: optional white space, `assistant`, blanks, then
/// `to=NAME` (each part possibly incomplete).
fn header_prefix(h: &str) -> bool {
    let mut rest = h.trim_start();
    if let Some(r) = rest.strip_prefix("assistant") {
        rest = r;
    } else if "assistant".starts_with(rest) {
        return true;
    }
    let rest = rest.trim_start_matches([' ', '\t']);
    if let Some(name) = rest.strip_prefix("to=") {
        let name = name.trim_end_matches([' ', '\t']);
        return name.chars().all(name_char);
    }
    "to=".starts_with(rest)
}

/// The recipient of a complete header (None: no `to=`).
fn recipient(h: &str) -> Option<&str> {
    let at = h.rfind("to=")?;
    let name = &h[at + 3..];
    let end = name.find(|c: char| !name_char(c)).unwrap_or(name.len());
    Some(&name[..end]).filter(|n| !n.is_empty())
}

/// Where a trailing ` to=NAME` (possibly incomplete) starts in a body's held-back text, if it has one:
/// after white space, or at the start of the held-back text when a word can start there (`at_word`).
fn header_tail(pending: &str, at_word: bool) -> Option<usize> {
    let trimmed = pending.trim_end_matches([' ', '\t']);
    let word_start = trimmed.rfind(|c: char| !(name_char(c) || c == '=')).map_or(0, |i| i + trimmed[i..].chars().next().unwrap().len_utf8());
    let word = &pending[word_start..];
    let word_core = word.trim_end_matches([' ', '\t']);
    let looks = if let Some(name) = word_core.strip_prefix("to=") { name.chars().all(name_char) } else { "to=".starts_with(word_core) && !word_core.is_empty() };
    if !looks {
        // Trailing blanks would belong to a header that follows them.
        return (trimmed.len() < pending.len()).then_some(trimmed.len());
    }
    // The blanks before the word belong to the header.
    let before = &pending[..word_start];
    let blank_start = before.trim_end_matches([' ', '\t']).len();
    if blank_start < word_start || (word_start == 0 && at_word) {
        Some(blank_start)
    } else if before.ends_with('\n') {
        Some(word_start)
    } else {
        None
    }
}

impl MuseState {
    /// A body ends: its held-back text, then its closing tag.
    fn close(&mut self, out: &mut String) {
        let pending = std::mem::take(&mut self.pending);
        self.emit_body(&pending, out);
        match self.mode {
            Mode::Reasoning => out.push_str("</think>"),
            Mode::Tool => out.push_str("\n</tool_call>"),
            _ => {}
        }
        self.mode = Mode::Header;
        self.header.clear();
        self.at_word = true;
    }

    fn emit_body(&mut self, text: &str, out: &mut String) {
        if text.is_empty() {
            return;
        }
        if self.mode != Mode::Dropped {
            out.push_str(text);
        }
        self.at_word = text.ends_with(char::is_whitespace);
    }

    /// A body opens for `recipient`.
    fn open(&mut self, recipient: Option<&str>, out: &mut String) {
        self.mode = match recipient {
            Some("self") => Mode::Reasoning,
            None | Some("user" | "commentary") => Mode::Content,
            Some("developer") => Mode::Dropped,
            Some(_) => Mode::Tool,
        };
        match self.mode {
            Mode::Reasoning => out.push_str("<think>"),
            Mode::Tool => out.push_str("<tool_call>\n"),
            _ => {}
        }
        self.header.clear();
        self.pending.clear();
        self.at_word = true;
    }

    /// Text tokens' text.
    fn text(&mut self, s: &str, out: &mut String) {
        if self.mode == Mode::Header {
            self.header.push_str(s);
            if header_prefix(&self.header) {
                return;
            }
            // Not a header: text without framing is content.
            let h = std::mem::take(&mut self.header);
            self.open(Some("user"), out);
            self.pending = h;
        } else {
            self.pending.push_str(s);
        }
        let keep = header_tail(&self.pending, self.at_word).unwrap_or(self.pending.len());
        let pending = std::mem::take(&mut self.pending);
        self.emit_body(&pending[..keep], out);
        self.pending = pending[keep..].to_string();
    }

    /// `<|message|>`: a header's end.
    fn message(&mut self, out: &mut String) {
        match self.mode {
            Mode::Header => {
                let h = std::mem::take(&mut self.header);
                self.open(recipient(&h), out);
            }
            _ => {
                // A header written into a body without <|start|>: the held-back ` to=NAME`.
                let pending = std::mem::take(&mut self.pending);
                let at = header_tail(&pending, self.at_word).filter(|&i| recipient(&pending[i..]).is_some());
                let (body, header) = match at {
                    Some(i) => pending.split_at(i),
                    None => (pending.as_str(), ""),
                };
                self.pending = body.to_string();
                self.close(out);
                self.open(recipient(header), out);
            }
        }
    }

    /// A control token (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>`); false for
    /// any other.
    fn push_special(&mut self, ids: &Ids, id: i32, out: &mut String) -> bool {
        if id == ids.start {
            if self.mode != Mode::Header {
                self.close(out);
            }
            self.header.clear();
        } else if id == ids.message {
            self.message(out);
        } else if id == ids.eom || id == ids.eot || id == ids.end {
            if self.mode != Mode::Header {
                self.close(out);
            }
            self.header.clear();
        } else {
            return false;
        }
        true
    }
}

/// Output ids from `state` on as text with plain tags; `state` advances to the end of `ids`. `special`
/// says which ids are special tokens (others are text, decoded in runs by `decode`).
pub fn output_text(
    ids: &[i32],
    marks: &Ids,
    state: &mut MuseState,
    special: &dyn Fn(i32) -> bool,
    decode: &dyn Fn(&[u32]) -> Result<String>,
) -> Result<String> {
    let mut out = String::new();
    let mut run: Vec<u32> = Vec::new();
    for &id in ids {
        if !special(id) {
            run.push(id as u32);
            continue;
        }
        if !run.is_empty() {
            let s = decode(&run)?;
            state.text(&s, &mut out);
            run.clear();
        }
        // Other special tokens (images, reserved) are not shown.
        state.push_special(marks, id, &mut out);
    }
    if !run.is_empty() {
        let s = decode(&run)?;
        state.text(&s, &mut out);
    }
    Ok(out)
}

/// Position in `ids` (an output) where the first tool message starts: its `<|start|>`, or its header's
/// first token when it has none.
pub fn tool_call_start(ids: &[i32], marks: &Ids, special: &dyn Fn(i32) -> bool, decode: &dyn Fn(&[u32]) -> Result<String>) -> Option<usize> {
    // Start of the current header: the last <|start|>, else the token after the last boundary.
    let mut from = 0;
    for (i, &id) in ids.iter().enumerate() {
        if id == marks.start {
            from = i;
        } else if id == marks.eom || id == marks.eot {
            from = i + 1;
        } else if id == marks.message {
            let text: Vec<u32> = ids[from..i].iter().filter(|&&t| !special(t)).map(|&t| t as u32).collect();
            let h = decode(&text).unwrap_or_default();
            if let Some(r) = recipient(&h)
                && !matches!(r, "self" | "user" | "commentary" | "developer")
            {
                if ids.get(from) == Some(&marks.start) {
                    return Some(from);
                }
                // No <|start|> (the turn's first header, or one written into a body): its first token.
                return Some(header_start(ids, from, i, special, decode));
            }
            from = i + 1;
        }
    }
    None
}

/// The first token of the ` to=NAME` header ending at `end` (a `<|message|>`) in a body that started at
/// `from`.
fn header_start(ids: &[i32], from: usize, end: usize, special: &dyn Fn(i32) -> bool, decode: &dyn Fn(&[u32]) -> Result<String>) -> usize {
    // A header is a few tokens.
    for j in (from.max(end.saturating_sub(16))..end).rev() {
        let text: Vec<u32> = ids[j..end].iter().filter(|&&t| !special(t)).map(|&t| t as u32).collect();
        let h = decode(&text).unwrap_or_default();
        if h.trim_start().starts_with("to=") {
            return j;
        }
    }
    from
}

// ---------------------------------------------------------------------------------------------------------
// Parsing: the plain-tag text into reasoning, content and tool calls.

/// Reasoning (the `self` messages' bodies joined by newlines, None when there were none), content (the
/// `user` and `commentary` bodies), and the tool calls in OpenAI form (each call's arguments typed by
/// the tool's schema, as Python's `json.dumps` writes them).
pub fn parse_output(text: &str, tools: Option<&Value>) -> (Option<String>, String, Vec<Value>) {
    let mut reasoning: Vec<&str> = Vec::new();
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        let think = rest.find("<think>");
        let call = rest.find("<tool_call>");
        let next = match (think, call) {
            (Some(t), Some(c)) => Some(t.min(c)),
            (a, b) => a.or(b),
        };
        let Some(at) = next else {
            content.push_str(rest);
            break;
        };
        content.push_str(&rest[..at]);
        if Some(at) == think {
            let body = &rest[at + "<think>".len()..];
            match body.find("</think>") {
                Some(e) => {
                    reasoning.push(&body[..e]);
                    rest = &body[e + "</think>".len()..];
                }
                None => {
                    reasoning.push(body);
                    break;
                }
            }
        } else {
            let body = &rest[at + "<tool_call>".len()..];
            let Some(e) = body.find("</tool_call>") else { break };
            for (name, args) in parse_atem(&body[..e], tools) {
                calls.push(json!({"name": name, "arguments": args.dumps()}));
            }
            rest = &body[e + "</tool_call>".len()..];
        }
    }
    let reasoning = (!reasoning.is_empty()).then(|| reasoning.join("\n"));
    (reasoning, content, calls)
}

/// The value of attribute `name="..."` in a tag's text.
fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!("{name}=\"");
    let mut from = 0;
    while let Some(i) = tag[from..].find(&pat) {
        let at = from + i;
        // A whole attribute name (not the end of a longer one).
        if at == 0 || tag[..at].ends_with(|c: char| c.is_whitespace()) {
            let v = &tag[at + pat.len()..];
            return v.find('"').map(|e| &v[..e]);
        }
        from = at + pat.len();
    }
    None
}

/// The complete `<atem:invoke>` blocks of a tool message's body: (name, arguments). The name is mapped
/// to a declared tool where the model wrote it doubled or with a stray suffix (see [`tool_name`]);
/// each parameter's value is typed by the tool's schema ([`typed_value`]).
pub fn parse_atem(body: &str, tools: Option<&Value>) -> Vec<(String, Json)> {
    const OPEN: &str = "<atem:invoke";
    const CLOSE: &str = "</atem:invoke>";
    const POPEN: &str = "<atem:parameter";
    const PCLOSE: &str = "</atem:parameter>";
    let names = declared_names(tools);
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find(OPEN) {
        let inv = &rest[i..];
        let Some(end) = inv.find(CLOSE) else { break };
        let block = &inv[..end];
        rest = &inv[end + CLOSE.len()..];
        // The opening tag ends at the first '>' (no '<' or '>' inside it).
        let Some(tag_end) = block[OPEN.len()..].find(['<', '>']).map(|j| j + OPEN.len()) else { continue };
        if !block[tag_end..].starts_with('>') {
            continue;
        }
        let Some(raw_name) = attr(&block[..tag_end], "name") else { continue };
        let name = tool_name(raw_name, &names);
        let schema = tool_schema(tools, &name);
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut params = &block[tag_end + 1..];
        while let Some(p) = params.find(POPEN) {
            let ptag = &params[p..];
            let Some(te) = ptag[POPEN.len()..].find(['<', '>']).map(|j| j + POPEN.len()) else { break };
            if !ptag[te..].starts_with('>') {
                params = &ptag[te..];
                continue;
            }
            let Some(key) = attr(&ptag[..te], "name") else {
                params = &ptag[te..];
                continue;
            };
            let value = &ptag[te + 1..];
            let Some(ve) = value.find(PCLOSE) else { break };
            let v = typed_value(&value[..ve], schema.and_then(|s| s.pointer(&format!("/properties/{}", pointer_escape(key)))));
            match args.iter_mut().find(|(k, _)| k == key) {
                Some(slot) => slot.1 = v,
                None => args.push((key.to_string(), v)),
            }
            params = &value[ve + PCLOSE.len()..];
        }
        out.push((name, Json::Object(args)));
    }
    out
}

fn pointer_escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// The names of the declared tools: functions by name, namespace members as `namespace.name`.
fn declared_names(tools: Option<&Value>) -> Vec<String> {
    let mut names = Vec::new();
    for t in tools.and_then(Value::as_array).into_iter().flatten() {
        if t.get("type").and_then(Value::as_str) == Some("namespace") {
            let ns = t.get("name").and_then(Value::as_str).unwrap_or("");
            for m in t.get("tools").and_then(Value::as_array).into_iter().flatten() {
                let f = m.get("function").unwrap_or(m);
                if let Some(n) = f.get("name").and_then(Value::as_str) {
                    names.push(format!("{ns}.{n}"));
                }
            }
        } else if let Some(n) = t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) {
            names.push(n.to_string());
        }
    }
    names
}

/// The parameters schema of the declared tool `name` (a function, or a namespace member).
pub fn tool_schema<'a>(tools: Option<&'a Value>, name: &str) -> Option<&'a Value> {
    for t in tools.and_then(Value::as_array).into_iter().flatten() {
        if t.get("type").and_then(Value::as_str) == Some("namespace") {
            let ns = t.get("name").and_then(Value::as_str).unwrap_or("");
            let Some(member) = name.strip_prefix(ns).and_then(|r| r.strip_prefix('.')) else { continue };
            for m in t.get("tools").and_then(Value::as_array).into_iter().flatten() {
                let f = m.get("function").unwrap_or(m);
                if f.get("name").and_then(Value::as_str) == Some(member) {
                    return Some(f.get("parameters").unwrap_or(&Value::Null));
                }
            }
        } else {
            let f = t.get("function").unwrap_or(t);
            if f.get("name").and_then(Value::as_str) == Some(name) {
                return Some(f.get("parameters").unwrap_or(&Value::Null));
            }
        }
    }
    None
}

/// The declared tool an emitted name means. The template lists a plain function `f` among the valid
/// recipients as `[func_name] (e.g., f)`, and the model sometimes writes `f.f`, `f.city` or `f.`: such a
/// name maps to `f` when `f` is declared and either the suffix repeats it or nothing declared lives
/// under `f.`. Any other name is kept as written.
pub fn tool_name(emitted: &str, declared: &[String]) -> String {
    if declared.is_empty() || declared.iter().any(|d| d == emitted) {
        return emitted.to_string();
    }
    if let Some((head, tail)) = emitted.split_once('.')
        && declared.iter().any(|d| d == head)
        && (head == tail || !declared.iter().any(|d| d.starts_with(&format!("{head}."))))
    {
        return head.to_string();
    }
    emitted.to_string()
}

/// The JSON types a property schema admits (None: any). `type` (a name or a list), else the union of
/// `anyOf` / `oneOf` members, else the types of `enum` / `const` values.
fn admitted(schema: &Value) -> Option<BTreeSet<&'static str>> {
    const TYPES: [&str; 7] = ["string", "integer", "number", "boolean", "array", "object", "null"];
    let canon = |s: &str| TYPES.iter().find(|&&t| t == s).copied();
    match schema.get("type") {
        Some(Value::String(t)) => return canon(t).map(|t| BTreeSet::from([t])),
        Some(Value::Array(a)) => return a.iter().map(|t| t.as_str().and_then(canon)).collect(),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = schema.get(key) {
            let mut all = BTreeSet::new();
            for m in members {
                all.extend(admitted(m)?);
            }
            return Some(all);
        }
    }
    let of = |v: &Value| -> &'static str {
        match v {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    };
    if let Some(Value::Array(values)) = schema.get("enum") {
        return Some(values.iter().map(of).collect());
    }
    schema.get("const").map(|c| BTreeSet::from([of(c)]))
}

fn json_type_ok(v: &Json, types: &BTreeSet<&str>) -> bool {
    match v {
        Json::Null => types.contains("null"),
        Json::Bool(_) => types.contains("boolean"),
        Json::Int(_) => types.contains("integer") || types.contains("number"),
        Json::Float(_) => types.contains("number"),
        Json::Str(_) => types.contains("string"),
        Json::Array(_) => types.contains("array"),
        Json::Object(_) => types.contains("object"),
    }
}

/// A parameter's value as written (`raw`, between the tags) typed by its property schema: kept as text
/// where the schema admits only strings; otherwise read as JSON (the text itself when it is not JSON),
/// and where the schema admits strings and other types, the JSON reading only when it is one of the
/// others. Without a schema for the property (or the tool): read as JSON, the text when it is not.
pub fn typed_value(raw: &str, property: Option<&Value>) -> Json {
    let types = property.and_then(admitted);
    if let Some(t) = &types
        && t.len() == 1
        && t.contains("string")
    {
        return Json::Str(raw.to_string());
    }
    let decoded = pyjson::parse(raw).unwrap_or_else(|_| Json::Str(raw.to_string()));
    match &types {
        Some(t) if t.contains("string") => {
            let mut others = t.clone();
            others.remove("string");
            if json_type_ok(&decoded, &others) { decoded } else { Json::Str(raw.to_string()) }
        }
        _ => decoded,
    }
}

#[cfg(test)]
pub(crate) mod tests;
