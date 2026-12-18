//! Mistral 5 chat format (tekken v15 instruct): OpenAI-style requests rendered into prompt ids
//! exactly as mistral_common 2.0 renders them, and the model's output ids parsed back into
//! reasoning, content and tool calls ([`output`]).
//!
//! Layout of a prompt:
//!
//! ```text
//! <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]                 each system message, where it stands
//! [AVAILABLE_TOOLS][{..tools..}][/AVAILABLE_TOOLS]    before the first user message only, if tools
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   ditto, always ("high" by default)
//! [INST]user text[/INST]
//! [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{"a": 1}</s>   past assistant turns
//! [TOOL_RESULTS]result[/TOOL_RESULTS]                 one block per result, in the calls' order
//! ```
//!
//! Requests are normalized first, as mistral_common does: consecutive user (or assistant) messages
//! merge, text parts join, tool results are sorted into the order of the calls they answer (call ids
//! are not part of the prompt), tool-call arguments are re-serialized the way Python's `json` writes
//! them. Reasoning sent back with a past assistant turn (`reasoning_content` / `reasoning`) is kept
//! in the prompt as `[THINK]..[/THINK]`; a turn sent back without it renders without it.

pub mod output;
pub mod pyjson;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, anyhow, bail, ensure};

pub use pyjson::Json;

use crate::tekken::{ImageConfig, Tekken};

/// Reasoning effort of the `[MODEL_SETTINGS]` block. A request without one renders as `High`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    High,
    Max,
}

impl Effort {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "low" => Ok(Effort::Low),
            "high" => Ok(Effort::High),
            "max" => Ok(Effort::Max),
            _ => bail!("reasoning_effort should be one of ['low', 'high', 'max'], got {s:?}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Max => "max",
        }
    }
}

/// Size of an image as loaded (before any resize).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    Image(ImageSize),
    /// Reasoning of an assistant turn; an unclosed one renders without `[/THINK]`.
    Think { text: String, closed: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

impl Content {
    /// Python truthiness: a non-empty string or list.
    fn is_empty(&self) -> bool {
        match self {
            Content::Text(s) => s.is_empty(),
            Content::Parts(p) => p.is_empty(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// The OpenAI call id: never rendered, but tool results are matched (sorted) by it.
    pub id: String,
    pub name: String,
    /// Arguments as JSON text (anything else is rendered as a JSON string).
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    System(Content),
    User(Content),
    Assistant { content: Option<Content>, tool_calls: Vec<ToolCall>, prefix: bool },
    Tool { call_id: String, name: Option<String>, content: Content },
}

impl Message {
    fn role(&self) -> Role {
        match self {
            Message::System(_) => Role::System,
            Message::User(_) => Role::User,
            Message::Assistant { .. } => Role::Assistant,
            Message::Tool { .. } => Role::Tool,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Json,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    pub messages: Vec<Message>,
    pub tools: Option<Vec<Tool>>,
    pub effort: Option<Effort>,
    /// The schema of `response_format` (json_object: any object or array), rendered into
    /// `[MODEL_SETTINGS]`.
    pub json_schema: Option<Json>,
}

/// An image's place in the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    /// Index of the image's first `[IMG]` in the ids.
    pub start: usize,
    /// Merged tokens per row and rows (`[IMG]`s per row; each row ends with `[IMG_BREAK]`, the last
    /// with `[IMG_END]`).
    pub cols: u32,
    pub rows: u32,
    /// The size the image is resized to: cols and rows times patch times merge.
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Encoded {
    pub ids: Vec<u32>,
    pub images: Vec<ImageSpan>,
}

/// Merged-token grid of an image: scaled down (aspect kept, sides rounded half to even) when a
/// side exceeds the maximum, then each side divided into patch*merge cells, rounding up.
pub fn image_grid(cfg: ImageConfig, size: ImageSize) -> (u32, u32) {
    let (mut w, mut h) = (size.width as f64, size.height as f64);
    let max = cfg.max_size as f64;
    let ratio = (h / max).max(w / max);
    if ratio > 1.0 {
        w = (w / ratio).round_ties_even().max(1.0);
        h = (h / ratio).round_ties_even().max(1.0);
    }
    let cell = (cfg.patch * cfg.merge) as f64;
    let cols = ((w - 1.0) / cell).floor() as u32 + 1;
    let rows = ((h - 1.0) / cell).floor() as u32 + 1;
    (cols, rows)
}

fn is_function_name(s: &str) -> bool {
    (1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

// ---------------------------------------------------------------------------------------------
// OpenAI request -> Request

fn content_from_openai(v: Option<&Json>, image: &mut dyn FnMut(&Json) -> Result<ImageSize>) -> Result<Option<Content>> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match v {
        Json::Str(s) => Ok(Some(Content::Text(s.clone()))),
        Json::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts {
                let kind = p.get("type").and_then(Json::as_str).ok_or_else(|| anyhow!("content part without a type"))?;
                out.push(match kind {
                    "text" => Part::Text(
                        p.get("text").and_then(Json::as_str).ok_or_else(|| anyhow!("text part without text"))?.to_string(),
                    ),
                    "image_url" | "image" => Part::Image(image(p)?),
                    "thinking" => Part::Think {
                        text: p
                            .get("thinking")
                            .and_then(Json::as_str)
                            .ok_or_else(|| anyhow!("thinking part without thinking"))?
                            .to_string(),
                        closed: p.field("closed").and_then(Json::as_bool).unwrap_or(true),
                    },
                    other => bail!("unsupported content part type {other:?}"),
                });
            }
            Ok(Some(Content::Parts(out)))
        }
        _ => bail!("content must be a string or a list of parts"),
    }
}

impl Request {
    /// An OpenAI chat-completion request (the parsed body). `image` gives the size of an image part
    /// (`image_url` or `image`). Reads messages, tools, reasoning_effort, response_format and
    /// continue_final_message.
    pub fn from_openai(body: &Json, image: &mut dyn FnMut(&Json) -> Result<ImageSize>) -> Result<Self> {
        let msgs = body.get("messages").and_then(Json::as_array).ok_or_else(|| anyhow!("messages must be an array"))?;
        let mut messages = Vec::with_capacity(msgs.len());
        for m in msgs {
            let role = m.get("role").and_then(Json::as_str).ok_or_else(|| anyhow!("message without a role"))?;
            messages.push(match role {
                "system" | "developer" => Message::System(
                    content_from_openai(m.get("content"), image)?.ok_or_else(|| anyhow!("System prompt must have content"))?,
                ),
                "user" => Message::User(
                    content_from_openai(m.get("content"), image)?.ok_or_else(|| anyhow!("content must be provided for user messages"))?,
                ),
                "tool" => Message::Tool {
                    call_id: m
                        .get("tool_call_id")
                        .and_then(Json::as_str)
                        .ok_or_else(|| anyhow!("tool_call_id must be provided for tool messages"))?
                        .to_string(),
                    name: m.field("name").and_then(Json::as_str).map(str::to_string),
                    content: content_from_openai(m.get("content"), image)?
                        .ok_or_else(|| anyhow!("content must be provided for tool messages"))?,
                },
                "assistant" => {
                    let mut content = content_from_openai(m.get("content"), image)?;
                    let reasoning = match (m.field("reasoning_content"), m.field("reasoning")) {
                        (None, None) => None,
                        (Some(a), None) | (None, Some(a)) => a.as_str(),
                        (Some(a), Some(b)) => {
                            ensure!(a == b, "`reasoning_content` and `reasoning` should be equal");
                            a.as_str()
                        }
                    };
                    if let Some(r) = reasoning.filter(|r| !r.is_empty()) {
                        let think = Part::Think { text: r.to_string(), closed: true };
                        content = Some(match content {
                            None => Content::Parts(vec![think]),
                            Some(Content::Text(t)) => Content::Parts(vec![think, Part::Text(t)]),
                            Some(Content::Parts(mut p)) => {
                                ensure!(
                                    !p.iter().any(|x| matches!(x, Part::Think { .. })),
                                    "message cannot have both thinking parts and a reasoning field"
                                );
                                p.insert(0, think);
                                Content::Parts(p)
                            }
                        });
                    }
                    let mut tool_calls = Vec::new();
                    for c in m.field("tool_calls").and_then(Json::as_array).unwrap_or(&[]) {
                        let f = c.get("function").ok_or_else(|| anyhow!("tool call without a function"))?;
                        let arguments = match f.get("arguments") {
                            None | Some(Json::Null) => "{}".to_string(),
                            Some(Json::Str(s)) => s.clone(),
                            Some(Json::Object(o)) => Json::Object(o.clone()).dumps(),
                            Some(_) => bail!("tool call arguments must be a string or an object"),
                        };
                        tool_calls.push(ToolCall {
                            id: c.field("id").and_then(Json::as_str).unwrap_or("null").to_string(),
                            name: f.get("name").and_then(Json::as_str).ok_or_else(|| anyhow!("tool call without a name"))?.to_string(),
                            arguments,
                        });
                    }
                    Message::Assistant { content, tool_calls, prefix: false }
                }
                other => bail!("unknown message role {other:?}"),
            });
        }
        if body.field("continue_final_message").and_then(Json::as_bool) == Some(true) {
            match messages.last_mut() {
                Some(Message::Assistant { prefix, .. }) => *prefix = true,
                _ => bail!("continue_final_message=True requires final message to be an assistant"),
            }
        }
        let tools = match body.field("tools") {
            None => None,
            Some(t) => {
                let list = t.as_array().ok_or_else(|| anyhow!("tools must be a list"))?;
                let mut tools = Vec::with_capacity(list.len());
                for t in list {
                    let f = t.field("function").ok_or_else(|| anyhow!("tool without a function"))?;
                    tools.push(Tool {
                        name: f.get("name").and_then(Json::as_str).ok_or_else(|| anyhow!("tool without a name"))?.to_string(),
                        description: f.field("description").and_then(Json::as_str).unwrap_or("").to_string(),
                        parameters: f.field("parameters").cloned().unwrap_or(Json::Object(Vec::new())),
                    });
                }
                Some(tools)
            }
        };
        let effort = match body.field("reasoning_effort") {
            None => None,
            Some(e) => Some(Effort::parse(e.as_str().ok_or_else(|| anyhow!("reasoning_effort must be a string"))?)?),
        };
        let json_schema = match body.field("response_format") {
            None => None,
            Some(rf) => match rf.get("type").and_then(Json::as_str).unwrap_or("text") {
                "text" => None,
                "json_object" => Some(pyjson::parse(r#"{"anyOf": [{"type": "object"}, {"type": "array"}]}"#)?),
                "json_schema" => Some(
                    rf.field("json_schema")
                        .and_then(|s| s.field("schema"))
                        .cloned()
                        .ok_or_else(|| anyhow!("Response format `json_schema` must define the schema"))?,
                ),
                other => bail!("unknown response_format type {other:?}"),
            },
        };
        Ok(Self { messages, tools, effort, json_schema })
    }
}

// ---------------------------------------------------------------------------------------------
// Normalization

/// `json.dumps(json.loads(s))`, or `s` when it is not JSON; empty arguments are `{}`.
fn normalize_arguments(s: &str) -> String {
    if s.is_empty() {
        return "{}".into();
    }
    match pyjson::parse(s) {
        Ok(v) => v.dumps(),
        Err(_) => s.to_string(),
    }
}

/// Contents of consecutive messages as one: text parts are concatenated (`chunk_join` inside a
/// message, `msg_join` between messages), other parts stay in place; a content of text only is a
/// string.
fn aggregate(contents: &[Option<&Content>], msg_join: &str, chunk_join: &str) -> Content {
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut has_text = false;
    for c in contents.iter().flatten() {
        if c.is_empty() {
            continue;
        }
        let new_message = has_text;
        match c {
            Content::Text(s) => {
                if new_message {
                    text.push_str(msg_join);
                }
                text.push_str(s);
                has_text = true;
            }
            Content::Parts(ps) => {
                let mut first_in_message = true;
                for p in ps {
                    match p {
                        Part::Text(t) => {
                            if t.is_empty() {
                                continue;
                            }
                            if has_text {
                                text.push_str(if new_message && first_in_message { msg_join } else { chunk_join });
                            }
                            text.push_str(t);
                            has_text = true;
                            first_in_message = false;
                        }
                        other => {
                            if has_text {
                                parts.push(Part::Text(std::mem::take(&mut text)));
                                has_text = false;
                            }
                            parts.push(other.clone());
                        }
                    }
                }
            }
        }
    }
    if parts.is_empty() {
        return Content::Text(text);
    }
    if has_text {
        parts.push(Part::Text(text));
    }
    Content::Parts(parts)
}

const MSG_JOIN: &str = "\n\n";
const CHUNK_JOIN: &str = "";

/// Merges runs of user and assistant messages, keeps system and tool messages one by one (tool
/// results sorted into the order of the calls since the last tool results).
fn normalize(messages: &[Message]) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].role();
        let mut j = i;
        while j < messages.len() && messages[j].role() == role {
            j += 1;
        }
        let run = &messages[i..j];
        match role {
            Role::System => {
                for m in run {
                    if let Message::System(c) = m {
                        out.push(Message::System(aggregate(&[Some(c)], MSG_JOIN, CHUNK_JOIN)));
                    }
                }
            }
            Role::User => {
                let cs: Vec<Option<&Content>> = run
                    .iter()
                    .map(|m| match m {
                        Message::User(c) => Some(c),
                        _ => None,
                    })
                    .collect();
                out.push(Message::User(aggregate(&cs, MSG_JOIN, CHUNK_JOIN)));
            }
            Role::Assistant => {
                let mut cs = Vec::new();
                let mut calls = Vec::new();
                let mut prefix = false;
                for m in run {
                    if let Message::Assistant { content, tool_calls, prefix: p } = m {
                        cs.push(content.as_ref());
                        calls.extend(tool_calls.iter().map(|c| ToolCall {
                            id: c.id.clone(),
                            name: c.name.clone(),
                            arguments: normalize_arguments(&c.arguments),
                        }));
                        prefix |= p;
                    }
                }
                call_ids.extend(calls.iter().map(|c| c.id.clone()));
                out.push(Message::Assistant {
                    content: Some(aggregate(&cs, MSG_JOIN, CHUNK_JOIN)),
                    tool_calls: calls,
                    prefix,
                });
            }
            Role::Tool => {
                let mut results: Vec<(usize, usize, Message)> = Vec::new();
                for (k, m) in run.iter().enumerate() {
                    if let Message::Tool { call_id, name, content } = m {
                        // As mistral_common's dict lookups: a repeated id counts at its last place.
                        let order = call_ids.iter().rposition(|c| c == call_id).unwrap_or(usize::MAX);
                        let last = run
                            .iter()
                            .rposition(|x| matches!(x, Message::Tool { call_id: c, .. } if c == call_id))
                            .unwrap_or(k);
                        results.push((
                            order,
                            last,
                            Message::Tool {
                                call_id: call_id.clone(),
                                name: name.clone(),
                                content: aggregate(&[Some(content)], MSG_JOIN, CHUNK_JOIN),
                            },
                        ));
                    }
                }
                results.sort_by_key(|(order, last, _)| (*order, *last));
                out.extend(results.into_iter().map(|(_, _, m)| m));
                call_ids.clear();
            }
        }
        i = j;
    }
    out
}

/// The checks of mistral_common's v15 request validator (test mode) on a normalized conversation.
fn validate(messages: &[Message], tools: &[Tool]) -> Result<()> {
    ensure!(!messages.is_empty(), "Conversation must have at least one message");
    let first = messages[0].role();
    if messages.len() == 1 {
        ensure!(
            matches!(first, Role::User | Role::System),
            "Conversation must start with a user message or system message"
        );
    } else {
        ensure!(first != Role::Tool, "Conversation must start with a user message or system message");
        // Only an assistant message that is not a prefix to continue may not end the conversation.
        if let Message::Assistant { prefix: false, .. } = &messages[messages.len() - 1] {
            bail!("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant");
        }
    }
    for w in messages.windows(2) {
        let (a, b) = (w[0].role(), w[1].role());
        let allowed = match a {
            Role::System => matches!(b, Role::User | Role::Assistant | Role::System),
            Role::User => matches!(b, Role::Assistant | Role::System | Role::User),
            Role::Assistant => matches!(b, Role::Assistant | Role::User | Role::Tool),
            Role::Tool => matches!(b, Role::Assistant | Role::Tool | Role::User),
        };
        ensure!(allowed, "Unexpected role '{}' after role '{}'", b.name(), a.name());
    }
    // Tool results answer the calls of the assistant message before them, once each.
    let mut expected: Vec<&str> = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for m in messages {
        match m {
            Message::Tool { call_id, .. } => {
                ensure!(!seen.contains(&call_id.as_str()), "Duplicate tool call id in tool results");
                ensure!(expected.contains(&call_id.as_str()), "Unexpected tool call id in tool results");
                seen.push(call_id);
            }
            Message::Assistant { tool_calls, .. } => {
                ensure!(expected.len() == seen.len(), "Not the same number of function calls and responses");
                expected.clear();
                seen.clear();
                for c in tool_calls {
                    ensure!(!expected.contains(&c.id.as_str()), "Duplicate tool call id in assistant message");
                    expected.push(&c.id);
                }
            }
            _ => {}
        }
    }
    for (k, m) in messages.iter().enumerate() {
        match m {
            Message::System(c) => {
                if let Content::Parts(p) = c {
                    ensure!(
                        p.iter().all(|x| matches!(x, Part::Text(_))),
                        "Unexpected content chunk types in system message"
                    );
                }
            }
            Message::User(c) => {
                if let Content::Parts(p) = c {
                    ensure!(!p.iter().any(|x| matches!(x, Part::Think { .. })), "thinking parts cannot be used in user message");
                }
            }
            Message::Tool { call_id, name, content } => {
                ensure!(
                    !call_id.is_empty() && call_id != "null",
                    "Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer."
                );
                if let Some(n) = name {
                    ensure!(is_function_name(n), "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64.");
                }
                if let Content::Parts(p) = content {
                    ensure!(!p.iter().any(|x| matches!(x, Part::Think { .. })), "thinking parts cannot be used in tool message");
                }
            }
            Message::Assistant { content, tool_calls, prefix } => {
                let has_content = content.as_ref().is_some_and(|c| !c.is_empty());
                ensure!(has_content || !tool_calls.is_empty(), "Assistant message must have either content or tool_calls, but not none.");
                if let Some(Content::Parts(p)) = content {
                    ensure!(!p.iter().any(|x| matches!(x, Part::Image(_))), "images cannot be used in assistant message");
                }
                for c in tool_calls {
                    ensure!(
                        !c.id.is_empty() && c.id != "null",
                        "Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer."
                    );
                    ensure!(is_function_name(&c.name), "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64.");
                }
                ensure!(!*prefix || k + 1 == messages.len(), "Assistant message with prefix True must be last message");
            }
        }
    }
    for t in tools {
        ensure!(is_function_name(&t.name), "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64.");
        ensure!(matches!(t.parameters, Json::Object(_)), "Invalid tool schema: parameters must be an object.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Encoding

/// Special ids of the v15 format.
#[derive(Clone, Copy, Debug)]
pub struct Ids {
    pub bos: u32,
    pub eos: u32,
    pub inst: u32,
    pub end_inst: u32,
    pub tools: u32,
    pub end_tools: u32,
    pub results: u32,
    pub end_results: u32,
    pub calls: u32,
    pub args: u32,
    pub img: u32,
    pub img_break: u32,
    pub img_end: u32,
    pub system: u32,
    pub end_system: u32,
    pub think: u32,
    pub end_think: u32,
    pub settings: u32,
    pub end_settings: u32,
}

impl Ids {
    pub fn of(tok: &Tekken) -> Result<Self> {
        let s = |t: &str| tok.special(t);
        Ok(Self {
            bos: s("<s>")?,
            eos: s("</s>")?,
            inst: s("[INST]")?,
            end_inst: s("[/INST]")?,
            tools: s("[AVAILABLE_TOOLS]")?,
            end_tools: s("[/AVAILABLE_TOOLS]")?,
            results: s("[TOOL_RESULTS]")?,
            end_results: s("[/TOOL_RESULTS]")?,
            calls: s("[TOOL_CALLS]")?,
            args: s("[ARGS]")?,
            img: s("[IMG]")?,
            img_break: s("[IMG_BREAK]")?,
            img_end: s("[IMG_END]")?,
            system: s("[SYSTEM_PROMPT]")?,
            end_system: s("[/SYSTEM_PROMPT]")?,
            think: s("[THINK]")?,
            end_think: s("[/THINK]")?,
            settings: s("[MODEL_SETTINGS]")?,
            end_settings: s("[/MODEL_SETTINGS]")?,
        })
    }
}

/// Renders chat requests for one tokenizer.
pub struct ChatFormat<'t> {
    pub tok: &'t Tekken,
    pub ids: Ids,
    image: Option<ImageConfig>,
    /// Effort of a request without one (the tokenizer's model-settings default).
    default_effort: Effort,
}

impl<'t> ChatFormat<'t> {
    pub fn new(tok: &'t Tekken) -> Result<Self> {
        ensure!(tok.version == "v15", "chat format v15 needs a v15 tokenizer, got {}", tok.version);
        let default_effort = match tok
            .model_settings
            .as_ref()
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(|r| r.get("default"))
            .and_then(|d| d.as_str())
        {
            Some(d) => Effort::parse(d).context("tokenizer's default reasoning effort")?,
            None => bail!("tokenizer has no model_settings_builder.reasoning_effort default"),
        };
        Ok(Self { tok, ids: Ids::of(tok)?, image: tok.image, default_effort })
    }

    /// The prompt of a request: normalized, validated and rendered.
    pub fn encode(&self, req: &Request) -> Result<Encoded> {
        let messages = normalize(&req.messages);
        let tools = req.tools.as_deref().unwrap_or(&[]);
        validate(&messages, tools)?;
        let first_user = messages.iter().position(|m| matches!(m, Message::User(_)));
        let mut e = Encoded { ids: vec![self.ids.bos], images: Vec::new() };
        for (k, m) in messages.iter().enumerate() {
            match m {
                Message::System(c) => {
                    e.ids.push(self.ids.system);
                    self.content(c, &mut e)?;
                    e.ids.push(self.ids.end_system);
                }
                Message::User(c) => {
                    if Some(k) == first_user {
                        if !tools.is_empty() {
                            e.ids.push(self.ids.tools);
                            e.ids.extend(self.tok.encode(&tools_json(tools)));
                            e.ids.push(self.ids.end_tools);
                        }
                        e.ids.push(self.ids.settings);
                        e.ids.extend(self.tok.encode(&self.settings_json(req)));
                        e.ids.push(self.ids.end_settings);
                    }
                    e.ids.push(self.ids.inst);
                    self.content(c, &mut e)?;
                    e.ids.push(self.ids.end_inst);
                }
                Message::Assistant { content, tool_calls, prefix } => {
                    match content {
                        Some(Content::Text(t)) if !t.is_empty() => {
                            // Only a prefix is continued by the model: its trailing spaces go.
                            e.ids.extend(self.tok.encode(if *prefix { t.trim_end_matches(' ') } else { t }));
                        }
                        Some(c @ Content::Parts(p)) if !p.is_empty() => self.content(c, &mut e)?,
                        _ => {}
                    }
                    for c in tool_calls {
                        e.ids.push(self.ids.calls);
                        e.ids.extend(self.tok.encode(&c.name));
                        e.ids.push(self.ids.args);
                        e.ids.extend(self.tok.encode(&render_arguments(&c.arguments)));
                    }
                    if !prefix {
                        e.ids.push(self.ids.eos);
                    }
                }
                Message::Tool { content, .. } => {
                    e.ids.push(self.ids.results);
                    self.content(content, &mut e)?;
                    e.ids.push(self.ids.end_results);
                }
            }
        }
        Ok(e)
    }

    /// `{"json_schema": ..., "reasoning_effort": ...}` (keys sorted, schema as given).
    fn settings_json(&self, req: &Request) -> String {
        let mut fields = Vec::new();
        if let Some(s) = &req.json_schema {
            fields.push(("json_schema", s.clone()));
        }
        fields.push(("reasoning_effort", Json::str(req.effort.unwrap_or(self.default_effort).as_str())));
        Json::object(fields).dumps()
    }

    /// A message content: text, or parts in order (an image that ends a run of text parts moves
    /// first).
    fn content(&self, c: &Content, e: &mut Encoded) -> Result<()> {
        let parts = match c {
            Content::Text(t) => {
                e.ids.extend(self.tok.encode(t));
                return Ok(());
            }
            Content::Parts(p) => p,
        };
        let moved;
        let parts: &[Part] = if parts.len() >= 2
            && matches!(parts[parts.len() - 1], Part::Image(_))
            && parts[..parts.len() - 1].iter().all(|p| matches!(p, Part::Text(_)))
        {
            let mut v = Vec::with_capacity(parts.len());
            v.push(parts[parts.len() - 1].clone());
            v.extend_from_slice(&parts[..parts.len() - 1]);
            moved = v;
            &moved
        } else {
            parts
        };
        for p in parts {
            match p {
                Part::Text(t) => e.ids.extend(self.tok.encode(t)),
                Part::Think { text, closed } => {
                    e.ids.push(self.ids.think);
                    e.ids.extend(self.tok.encode(text));
                    if *closed {
                        e.ids.push(self.ids.end_think);
                    }
                }
                Part::Image(size) => self.image(*size, e)?,
            }
        }
        Ok(())
    }

    fn image(&self, size: ImageSize, e: &mut Encoded) -> Result<()> {
        let cfg = self.image.ok_or_else(|| anyhow!("this tokenizer has no image settings"))?;
        ensure!(size.width > 0 && size.height > 0, "empty image");
        let (cols, rows) = image_grid(cfg, size);
        let start = e.ids.len();
        for r in 0..rows {
            e.ids.extend(std::iter::repeat_n(self.ids.img, cols as usize));
            e.ids.push(if r + 1 == rows { self.ids.img_end } else { self.ids.img_break });
        }
        let cell = cfg.patch * cfg.merge;
        e.images.push(ImageSpan { start, cols, rows, width: cols * cell, height: rows * cell });
        Ok(())
    }
}

/// `[{"type": "function", "function": {"name": .., "description": .., "parameters": ..}}, ..]`.
fn tools_json(tools: &[Tool]) -> String {
    Json::Array(
        tools
            .iter()
            .map(|t| {
                Json::object(vec![
                    ("type", Json::str("function")),
                    (
                        "function",
                        Json::object(vec![
                            ("name", Json::str(&t.name)),
                            ("description", Json::str(&t.description)),
                            ("parameters", t.parameters.clone()),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
    .dumps()
}

/// Arguments of a past call as rendered: the JSON re-serialized, or a JSON string of the text when
/// it is not JSON.
fn render_arguments(normalized: &str) -> String {
    match pyjson::parse(normalized) {
        Ok(v) => v.dumps(),
        Err(_) => Json::str(normalized).dumps(),
    }
}
