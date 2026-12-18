//! The model's output ids as an OpenAI reply: reasoning between `[THINK]` and `[/THINK]`, content,
//! and tool calls `[TOOL_CALLS]name[ARGS]{json}` (several in a row for parallel calls), up to `</s>`.
//!
//! The format carries no call ids: each call gets a synthesized one here. The next request sends
//! the calls back with those ids and the results with matching `tool_call_id`s; the encoder sorts
//! the results into the calls' order, which is all the model sees of the pairing.
//!
//! Streaming: [`OutputParser::push`] takes one id at a time and returns the text it completes as
//! [`Event`]s (a character split across tokens comes out once complete). [`OutputParser::finish`]
//! gives the whole reply, with the problems the server's tool-call retry looks at (a call cut off
//! before `[ARGS]`, arguments that are not JSON, an unknown tool).

use anyhow::Result;

use super::Ids;
use super::pyjson;
use crate::tekken::{StreamDecoder, Tekken};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// A call's name is complete (at its `[ARGS]`).
    CallStart { index: usize, id: String, name: String },
    CallArgs { index: usize, delta: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// The arguments as generated (JSON text when well formed).
    pub arguments: String,
    /// `[ARGS]` was reached.
    pub has_args: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Parsed {
    /// Reasoning, when the reply opened `[THINK]` (closed or not).
    pub reasoning: Option<String>,
    /// `[/THINK]` was reached.
    pub reasoning_closed: bool,
    pub content: String,
    pub calls: Vec<Call>,
    /// `</s>` was reached (else the generation stopped early).
    pub finished: bool,
    /// Malformed or partial tool calls and stray control tokens.
    pub problems: Vec<String>,
}

impl Parsed {
    /// The first problem with the tool calls, if any (for the server's retry).
    pub fn call_problem(&self) -> Option<&str> {
        self.problems.iter().find(|p| p.starts_with("tool call")).map(String::as_str)
    }

    /// The calls in OpenAI form: `[{"id", "type": "function", "function": {"name", "arguments"}}]`.
    pub fn openai_tool_calls(&self) -> serde_json::Value {
        serde_json::Value::Array(
            self.calls
                .iter()
                .map(|c| {
                    serde_json::json!({"id": c.id, "type": "function",
                                       "function": {"name": c.name, "arguments": c.arguments}})
                })
                .collect(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Nothing but special tokens yet.
    Start,
    Think,
    Content,
    Name,
    Args,
    Done,
}

/// Synthesized OpenAI call ids: 9 alphanumeric characters, as Mistral's own ids.
pub struct CallIds {
    state: u64,
}

impl CallIds {
    pub fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    pub fn next_id(&mut self) -> String {
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        // splitmix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (0..9)
            .map(|_| {
                let c = ALPHABET[(z % 62) as usize] as char;
                z /= 62;
                c
            })
            .collect()
    }
}

pub struct OutputParser<'t> {
    tok: &'t Tekken,
    ids: Ids,
    /// Tool names of the request (calls to others are problems); `None`: no check.
    tools: Option<Vec<String>>,
    call_ids: CallIds,
    state: State,
    text: StreamDecoder,
    out: Parsed,
}

impl<'t> OutputParser<'t> {
    pub fn new(tok: &'t Tekken, tools: Option<Vec<String>>, seed: u64) -> Result<Self> {
        Ok(Self {
            tok,
            ids: Ids::of(tok)?,
            tools,
            call_ids: CallIds::new(seed),
            state: State::Start,
            text: StreamDecoder::default(),
            out: Parsed::default(),
        })
    }

    /// Appends decoded text to the current part.
    fn add(&mut self, s: String, events: &mut Vec<Event>) {
        if s.is_empty() {
            return;
        }
        match self.state {
            State::Start | State::Content => {
                self.state = State::Content;
                self.out.content.push_str(&s);
                events.push(Event::Content(s));
            }
            State::Think => {
                self.out.reasoning.get_or_insert_with(String::new).push_str(&s);
                events.push(Event::Reasoning(s));
            }
            State::Name => self.out.calls.last_mut().expect("open call").name.push_str(&s),
            State::Args => {
                let index = self.out.calls.len() - 1;
                self.out.calls[index].arguments.push_str(&s);
                events.push(Event::CallArgs { index, delta: s });
            }
            State::Done => {}
        }
    }

    /// Ends the current part (its held-back bytes included).
    fn flush(&mut self, events: &mut Vec<Event>) {
        let rest = self.text.finish();
        self.add(rest, events);
    }

    /// One generated id; returns what it completes.
    pub fn push(&mut self, id: u32) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if self.state == State::Done {
            return Ok(events);
        }
        let ids = self.ids;
        if !self.tok.is_special(id) {
            let s = self.text.push(self.tok, id)?;
            self.add(s, &mut events);
            return Ok(events);
        }
        if id == ids.eos {
            self.flush(&mut events);
            self.out.finished = true;
            self.state = State::Done;
        } else if id == ids.think {
            if self.state == State::Start && self.out.reasoning.is_none() {
                self.state = State::Think;
                self.out.reasoning = Some(String::new());
            } else {
                self.out.problems.push("[THINK] after the start of the reply".into());
            }
        } else if id == ids.end_think {
            if self.state == State::Think {
                self.flush(&mut events);
                self.out.reasoning_closed = true;
                self.state = State::Content;
            } else {
                self.out.problems.push("[/THINK] outside reasoning".into());
            }
        } else if id == ids.calls {
            self.flush(&mut events);
            let call_id = self.call_ids.next_id();
            self.out.calls.push(Call { id: call_id, name: String::new(), arguments: String::new(), has_args: false });
            self.state = State::Name;
        } else if id == ids.args {
            if self.state == State::Name {
                self.flush(&mut events);
                let index = self.out.calls.len() - 1;
                let call = &mut self.out.calls[index];
                call.has_args = true;
                events.push(Event::CallStart { index, id: call.id.clone(), name: call.name.clone() });
                self.state = State::Args;
            } else {
                self.out.problems.push("[ARGS] outside a tool call".into());
            }
        } else {
            let name = &self.tok.specials()[id as usize].text;
            self.out.problems.push(format!("unexpected control token {name}"));
        }
        Ok(events)
    }

    /// The whole reply so far, with its tool calls checked.
    pub fn finish(mut self) -> Parsed {
        let mut events = Vec::new();
        self.flush(&mut events);
        let mut problems = Vec::new();
        for c in &self.out.calls {
            if !c.has_args {
                problems.push(format!("tool call {:?} cut off before its arguments", c.name));
                continue;
            }
            if !super::is_function_name(&c.name) {
                problems.push(format!("tool call name {:?} is not a valid function name", c.name));
            } else if let Some(t) = &self.tools
                && !t.contains(&c.name)
            {
                problems.push(format!("tool call to unknown tool {:?}", c.name));
            }
            match pyjson::parse(&c.arguments) {
                Ok(pyjson::Json::Object(_)) => {}
                Ok(_) => problems.push(format!("tool call {:?} arguments are not a JSON object", c.name)),
                Err(e) => problems.push(format!("tool call {:?} arguments are not JSON: {e}", c.name)),
            }
        }
        self.out.problems.extend(problems);
        self.out
    }
}

/// Parses complete output ids at once.
pub fn parse(tok: &Tekken, ids: &[u32], tools: Option<Vec<String>>, seed: u64) -> Result<Parsed> {
    let mut p = OutputParser::new(tok, tools, seed)?;
    for &id in ids {
        p.push(id)?;
    }
    Ok(p.finish())
}
