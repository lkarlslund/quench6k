//! Tokenizer and chat template of the checkpoint (`tokenizer.json`, `chat_template.jinja`; for Qwen4, whose
//! own encoder is Python code, the compatibility versions in `tokenizer-compat/`).

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

pub use crate::muse_chat::MuseState;

pub struct Chat {
    tokenizer: tokenizers::Tokenizer,
    env: minijinja::Environment<'static>,
    /// Generation stops at these tokens (`generation_config.json` eos ids and `<|im_end|>`).
    pub stop_tokens: Vec<i32>,
    im_start: Option<i32>,
    /// Hy4-flash's tags (`<think:opensource>`, `<tool_call:opensource>`, ...): decoded output is rewritten to
    /// the plain tags the server parses, and reasoning efforts map to the template's no_think/high/max.
    pub hy4: bool,
    /// Inkling 2's message tokens (`<|message_model|>`, `<|content_thinking|>`, ...): decoded output is
    /// rewritten to `<think>` / `<tool_call>` text (see [`InkState`]).
    pub inkling: bool,
    /// Nemotron-H (`nemotron_h` in config.json): the template takes enable_thinking, low_effort and
    /// truncate_history_thinking (see [`nemotron_vars`]).
    pub nemotron: bool,
    /// Qwen4 (`qwen4_moe`): the template takes enable_thinking and reasoning_effort xhigh, high, low or
    /// off (see [`qwen4_vars`]).
    pub qwen4: bool,
    /// Mistral 5 (tekken.json, no tokenizer.json): prompts render through [`crate::mistral5_chat`], and decoded
    /// output is rewritten to the plain tags the server parses (see [`M5Chat::text`]).
    pub m5: Option<Box<M5Chat>>,
    /// Muse Glimmer (`muse_glimmer`): prompts render from the request as sent ([`Chat::render_muse`]), and
    /// output is rewritten to the plain tags the server parses (see [`crate::muse_chat`]).
    pub muse: Option<Box<MuseChat>>,
    /// Encodings of `<|im_start|>`-delimited prompt segments (see [`Chat::encode`]) and their total
    /// text bytes.
    segments: std::sync::Mutex<(std::collections::HashMap<String, Vec<i32>>, usize)>,
}

/// Cached segment text beyond which the segment cache starts over.
const SEGMENT_CACHE_BYTES: usize = 64 << 20;

impl Chat {
    /// `template`: a chat template file overriding the model's `chat_template.jinja`.
    pub fn load(model_dir: &Path, template: Option<&Path>) -> Result<Self> {
        let tekken = crate::tekken::tokenizer_path(model_dir);
        if !model_dir.join("tokenizer.json").exists() && tekken.exists() {
            anyhow::ensure!(template.is_none(), "this model's chat format is built in (no chat template file)");
            let m5 = M5Chat::load(&tekken)?;
            return Ok(Self {
                hy4: false,
                inkling: false,
                nemotron: false,
                qwen4: false,
                tokenizer: tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                env: minijinja::Environment::new(),
                stop_tokens: vec![m5.eos as i32],
                im_start: None,
                m5: Some(Box::new(m5)),
                muse: None,
                segments: Default::default(),
            });
        }
        let model_type = std::fs::read(model_dir.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v.get("model_type").and_then(Value::as_str).map(String::from));
        let qwen4 = model_type.as_deref() == Some("qwen4_moe");
        // Qwen4 ships its tokenizer and chat encoding as Python code (tiktoken); the tokenizer.json and
        // Jinja template of tokenizer-compat/ are the same vocabulary and the same rendered text.
        let compat = model_dir.join("tokenizer-compat");
        let tok_dir = if !model_dir.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists() {
            compat.as_path()
        } else {
            model_dir
        };
        let tokenizer = if qwen4 {
            // Qwen4's compatibility tokenizer marks the reasoning and tool-call tags special, so decoding
            // without special tokens would drop them; they are text the server parses, as in Flash-Next's.
            let path = tok_dir.join("tokenizer.json");
            let mut json: Value = serde_json::from_slice(
                &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
            )?;
            for t in json["added_tokens"].as_array_mut().into_iter().flatten() {
                let tag = t["content"].as_str().unwrap_or("");
                if ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"].contains(&tag) {
                    t["special"] = Value::Bool(false);
                }
            }
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json)?)
                .map_err(|e| anyhow!("tokenizer.json: {e}"))?
        } else {
            tokenizers::Tokenizer::from_file(tok_dir.join("tokenizer.json"))
                .map_err(|e| anyhow!("tokenizer.json: {e}"))?
        };
        let template_path = template
            .map(Path::to_path_buf)
            .unwrap_or_else(|| tok_dir.join("chat_template.jinja"));
        let source = std::fs::read_to_string(&template_path)
            .with_context(|| format!("chat template {}", template_path.display()))?;
        // transformers' {% generation %} marks the assistant tokens for training masks; it renders its body.
        let source = ["{%- generation -%}", "{%- endgeneration -%}", "{% generation %}", "{% endgeneration %}"]
            .iter()
            .fold(source, |s, tag| s.replace(tag, ""));
        // Other spellings (Muse Glimmer's `{%- generation %}` .. `{%- endgeneration %}`): a block that always
        // renders, with the tags' whitespace control kept.
        let source = generation_blocks(&source);
        let mut env = minijinja::Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // transformers' strftime_now (the "Current date" line of Muse Glimmer's template).
        env.add_function("strftime_now", |fmt: String| -> String { crate::muse_chat::strftime_now(&fmt) });
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        if source.contains("ensure_ascii") || qwen4 {
            // Templates written for Python's json.dumps (Flint's, Qwen4's): ", " and ": " separators,
            // non-ASCII kept, keyword arguments accepted.
            env.add_filter(
                "tojson",
                |v: minijinja::Value,
                 kwargs: minijinja::value::Kwargs|
                 -> Result<minijinja::Value, minijinja::Error> {
                    let _: Option<minijinja::Value> = kwargs.get("ensure_ascii")?;
                    kwargs.assert_all_used()?;
                    let json = serde_json::to_value(&v).map_err(|e| {
                        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
                    })?;
                    Ok(minijinja::Value::from_safe_string(py_json(&json)))
                },
            );
        }
        if source.contains("separators=") {
            // Templates passing Python json.dumps arguments (Inkling's): sort_keys, separators (compact
            // when given, else ", " and ": "), ensure_ascii (ignored: non-ASCII is kept).
            env.add_filter(
                "tojson",
                |v: minijinja::Value,
                 kwargs: minijinja::value::Kwargs|
                 -> Result<minijinja::Value, minijinja::Error> {
                    let sort: Option<bool> = kwargs.get("sort_keys")?;
                    let seps: Option<minijinja::Value> = kwargs.get("separators")?;
                    let _: Option<minijinja::Value> = kwargs.get("ensure_ascii")?;
                    kwargs.assert_all_used()?;
                    let json = serde_json::to_value(&v).map_err(|e| {
                        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
                    })?;
                    let json = if sort.unwrap_or(false) { sorted_json(&json) } else { json };
                    let text = if seps.is_some() { json.to_string() } else { py_json(&json) };
                    Ok(minijinja::Value::from_safe_string(text))
                },
            );
        }
        let muse = model_type.as_deref() == Some("muse_glimmer");
        if muse {
            // Python's json.dumps (", " and ": ", non-ASCII kept) over mappings in their key order.
            env.add_filter(
                "tojson",
                |v: minijinja::Value, kwargs: minijinja::value::Kwargs| -> Result<minijinja::Value, minijinja::Error> {
                    let _: Option<minijinja::Value> = kwargs.get("ensure_ascii")?;
                    kwargs.assert_all_used()?;
                    Ok(minijinja::Value::from_safe_string(crate::muse_chat::value_json(&v)?.dumps()))
                },
            );
            env.set_trim_blocks(true);
            env.set_lstrip_blocks(true);
        }
        let nemotron = model_type.as_deref() == Some("nemotron_h");
        if nemotron {
            // transformers renders chat templates with trim_blocks and lstrip_blocks; the Nemotron-H template
            // relies on them (block tags without `-`).
            env.set_trim_blocks(true);
            env.set_lstrip_blocks(true);
        }
        env.add_template_owned("chat", source)?;
        let mut stop_tokens = Vec::new();
        if let Ok(text) = std::fs::read_to_string(model_dir.join("generation_config.json")) {
            let cfg: Value = serde_json::from_str(&text)?;
            match &cfg["eos_token_id"] {
                Value::Array(a) => {
                    stop_tokens.extend(a.iter().filter_map(|v| v.as_i64()).map(|v| v as i32))
                }
                Value::Number(n) => stop_tokens.extend(n.as_i64().map(|v| v as i32)),
                _ => {}
            }
        }
        if let Some(id) = tokenizer.token_to_id("<|im_end|>") {
            if !stop_tokens.contains(&(id as i32)) {
                stop_tokens.push(id as i32);
            }
        }
        let im_start = tokenizer.token_to_id("<|im_start|>").map(|i| i as i32);
        let muse = if muse { Some(Box::new(MuseChat::new(&tokenizer, model_dir)?)) } else { None };
        let hy4 = tokenizer.token_to_id("<think:opensource>").is_some();
        let inkling = tokenizer.token_to_id("<|content_invoke_tool_json|>").is_some();
        Ok(Self {
            hy4,
            inkling,
            nemotron,
            qwen4,
            tokenizer,
            env,
            stop_tokens,
            im_start,
            m5: None,
            muse,
            segments: Default::default(),
        })
    }

    /// Muse Glimmer: the request as sent (`body`, key order kept) through the template, with the effort
    /// (None: the template's default) and, thinking off, an empty closed reasoning message after the
    /// generation prompt.
    pub fn render_muse(&self, body: &crate::mistral5_chat::Json, effort: Option<&str>, thinking_off: bool) -> Result<String> {
        let m = self.muse.as_ref().ok_or_else(|| anyhow!("not a Muse Glimmer checkpoint"))?;
        let vars = crate::muse_chat::template_vars(body, effort, &m.bos)?;
        let mut text = self.env.get_template("chat")?.render(crate::muse_chat::context(vars))?;
        if thinking_off {
            anyhow::ensure!(text.ends_with("<|start|>assistant"), "the template's prompt does not end with the generation prompt");
            text.push_str(crate::muse_chat::THINKING_OFF);
        }
        Ok(text)
    }

    /// Renders `messages` (OpenAI-style JSON) with an open assistant turn.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<String> {
        let tmpl = self.env.get_template("chat")?;
        // OpenAI sends tool-call arguments as a JSON string; the template iterates them as a mapping.
        let mut messages = messages.clone();
        for m in messages.as_array_mut().into_iter().flatten() {
            for call in m
                .get_mut("tool_calls")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if let Some(args) = call.pointer_mut("/function/arguments") {
                    if let Some(parsed) = args
                        .as_str()
                        .and_then(|text| serde_json::from_str::<Value>(text).ok())
                    {
                        *args = parsed;
                    }
                }
            }
        }
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), messages);
        ctx.insert("add_generation_prompt".into(), Value::Bool(true));
        if let Some(t) = tools.filter(|t| !t.is_null()) {
            ctx.insert("tools".into(), t.clone());
        }
        if self.hy4 {
            // The Hy4-flash template takes only reasoning_effort: no_think, high (default) or max.
            let effort = match (enable_thinking, reasoning_effort) {
                (Some(false), _) | (_, Some("none" | "minimal" | "no_think")) => "no_think",
                (_, Some("max" | "xhigh")) => "max",
                _ => "high",
            };
            ctx.insert("reasoning_effort".into(), Value::String(effort.into()));
        } else if self.inkling {
            // The Inkling template takes only reasoning_effort (none .. max); thinking off is "none".
            let effort = match (enable_thinking, reasoning_effort) {
                (_, Some(e)) => Some(e),
                (Some(false), None) => Some("none"),
                _ => None,
            };
            if let Some(e) = effort {
                ctx.insert("reasoning_effort".into(), Value::String(e.into()));
            }
        } else if self.nemotron {
            ctx.extend(nemotron_vars(enable_thinking, reasoning_effort));
        } else if self.qwen4 {
            ctx.extend(qwen4_vars(enable_thinking, reasoning_effort));
        } else {
            if let Some(e) = enable_thinking {
                ctx.insert("enable_thinking".into(), Value::Bool(e));
            }
            if let Some(r) = reasoning_effort {
                ctx.insert("reasoning_effort".into(), Value::String(r.into()));
            }
        }
        Ok(tmpl.render(minijinja::Value::from_serialize(&ctx))?)
    }

    /// Snapshot positions for prefix reuse: the start of the prompt's final turn (its last
    /// `<|im_start|>`), which the next request of the same conversation shares.
    /// Expands each `<|image_pad|>` placeholder of `ids` (in order) into one token per merged image
    /// token, and each `<|video_pad|>` into, per temporal group,
    /// `<{t:.1} seconds><|vision_start|>` + one pad per merged token + `<|vision_end|>` (the HF
    /// Qwen3-VL processor's expansion).
    pub fn expand_media(
        &self,
        ids: &[i32],
        images: Vec<quench6k_engine::vision::VisionInput>,
        videos: Vec<quench6k_engine::vision::VideoClip>,
    ) -> Result<(
        Vec<i32>,
        Vec<std::sync::Arc<quench6k_engine::session::ImageInput>>,
    )> {
        use quench6k_engine::session::ImageInput;
        if images.is_empty() && videos.is_empty() {
            return Ok((ids.to_vec(), Vec::new()));
        }
        let token = |t: &str| {
            self.token_id(t)
                .ok_or_else(|| anyhow::anyhow!("tokenizer has no {t}"))
        };
        let (pad, vpad, vstart, vend) = (
            token("<|image_pad|>")?,
            token("<|video_pad|>")?,
            token("<|vision_start|>")?,
            token("<|vision_end|>")?,
        );
        let found = ids.iter().filter(|&&t| t == pad).count();
        anyhow::ensure!(
            found == images.len(),
            "{} images for {found} image placeholders",
            images.len()
        );
        let vfound = ids.iter().filter(|&&t| t == vpad).count();
        anyhow::ensure!(
            vfound == videos.len(),
            "{} videos for {vfound} video placeholders",
            videos.len()
        );
        let mut out = Vec::with_capacity(ids.len());
        let mut spans = Vec::with_capacity(images.len() + videos.len());
        let (mut it, mut vt) = (images.into_iter(), videos.into_iter());
        for &t in ids {
            if t == pad {
                let input = it.next().unwrap();
                let start = out.len();
                out.extend(std::iter::repeat_n(pad, input.tokens()));
                spans.push(std::sync::Arc::new(ImageInput {
                    starts: vec![start],
                    input,
                }));
            } else if t == vpad {
                let clip = vt.next().unwrap();
                let per = clip.input.tokens() / clip.input.grid[0];
                let mut starts = Vec::with_capacity(clip.timestamps.len());
                for ts in &clip.timestamps {
                    out.extend(self.encode(&format!("<{ts:.1} seconds>"))?);
                    out.push(vstart);
                    starts.push(out.len());
                    out.extend(std::iter::repeat_n(vpad, per));
                    out.push(vend);
                }
                spans.push(std::sync::Arc::new(ImageInput {
                    starts,
                    input: clip.input,
                }));
            } else {
                out.push(t);
            }
        }
        Ok((out, spans))
    }

    pub fn boundaries(&self, ids: &[i32]) -> Vec<usize> {
        if let Some(m) = &self.muse {
            // Muse Glimmer: after the last <|eot|> (the assistant turn starts there; thinking off adds an
            // empty reasoning message the next request's history does not have).
            return ids.iter().rposition(|&i| i == m.ids.eot).map(|p| p + 1).into_iter().collect();
        }
        self.im_start
            .and_then(|t| ids.iter().rposition(|&i| i == t))
            .into_iter()
            .filter(|&p| p > 0)
            .collect()
    }

    pub fn token_id(&self, text: &str) -> Option<i32> {
        if let Some(m) = &self.m5 {
            return m.tok.special(text).ok().map(|i| i as i32);
        }
        self.tokenizer.token_to_id(text).map(|i| i as i32)
    }

    /// Token ids of `text`. The tokenizer splits at the special token `<|im_start|>`, so the text
    /// between two of them encodes independently of the rest; those segments' encodings are cached,
    /// and a conversation re-sent with a new turn (as agents do) only tokenizes its new messages.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let mark = if self.muse.is_some() { "<|start|>" } else { "<|im_start|>" };
        if let Some(m) = &self.m5 {
            // Raw prompts: special tokens written as text are those tokens.
            return Ok(m.tok.encode_with_specials(text).into_iter().map(|i| i as i32).collect());
        }
        if (self.im_start.is_none() && self.muse.is_none()) || text.len() < 4096 {
            return self.encode_plain(text);
        }
        let mut cuts: Vec<usize> = text.match_indices(mark).map(|(i, _)| i).collect();
        if cuts.first() != Some(&0) {
            cuts.insert(0, 0);
        }
        cuts.push(text.len());
        let mut ids = Vec::new();
        for w in cuts.windows(2) {
            let seg = &text[w[0]..w[1]];
            if let Some(v) = self.segments.lock().unwrap().0.get(seg) {
                ids.extend_from_slice(v);
                continue;
            }
            let v = self.encode_plain(seg)?;
            ids.extend_from_slice(&v);
            let mut cache = self.segments.lock().unwrap();
            if cache.1 + seg.len() > SEGMENT_CACHE_BYTES {
                *cache = Default::default();
            }
            cache.1 += seg.len();
            cache.0.insert(seg.to_string(), v);
        }
        if std::env::var_os("QUENCH6K_CHECK_ENCODE").is_some() {
            anyhow::ensure!(
                ids == self.encode_plain(text)?,
                "segmented encoding differs from the whole text's"
            );
        }
        Ok(ids)
    }

    /// The tokenizer's ids of `text` (no segment cache).
    #[cfg(test)]
    pub(crate) fn tokenizer_ids(&self, text: &str) -> Vec<i32> {
        self.encode_plain(text).unwrap()
    }

    fn encode_plain(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> Result<String> {
        if let Some(m) = &self.m5 {
            return if skip_special { m.text(ids, &mut false) } else { m.tok.decode(&ids.iter().map(|&i| i as u32).collect::<Vec<_>>(), true) };
        }
        if skip_special && self.muse.is_some() {
            return self.muse_text(ids, &mut MuseState::default());
        }
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        if self.inkling {
            let ids: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
            return self.inkling_text(&ids, &mut InkState::Outside);
        }
        let text = self
            .tokenizer
            .decode(&ids, skip_special)
            .map_err(|e| anyhow!("detokenize: {e}"))?;
        Ok(if self.hy4 { hy4_plain_tags(&text) } else { text })
    }

    /// Inkling output from `state` on, with its message tokens as plain tags: thinking as
    /// `<think>...</think>`, a tool call as `<tool_call>\n{json}\n</tool_call>` (the call's header name
    /// dropped), text messages as their text; `state` advances to the end of `ids`.
    pub fn inkling_text(&self, ids: &[i32], state: &mut InkState) -> Result<String> {
        let mut out = String::new();
        let mut run: Vec<u32> = Vec::new();
        let flush = |run: &mut Vec<u32>, out: &mut String| -> Result<()> {
            if !run.is_empty() {
                out.push_str(&self.tokenizer.decode(run, false).map_err(|e| anyhow!("detokenize: {e}"))?);
                run.clear();
            }
            Ok(())
        };
        for &id in ids {
            let special = match id {
                ink::MESSAGE_MODEL => Some((InkState::Header, "")),
                ink::THINKING => Some((InkState::Thinking, "<think>")),
                ink::TEXT => Some((InkState::Text, "")),
                ink::TOOL_JSON | ink::TOOL_TEXT => Some((InkState::Tool, "<tool_call>\n")),
                ink::END_MESSAGE => Some((
                    InkState::Outside,
                    match state {
                        InkState::Thinking => "</think>",
                        InkState::Tool => "\n</tool_call>",
                        _ => "",
                    },
                )),
                _ if self.tokenizer.id_to_token(id as u32).is_some_and(|t| t.starts_with("<|") && t.ends_with("|>")) => {
                    Some((*state, ""))
                }
                _ => None,
            };
            match special {
                Some((next, text)) => {
                    flush(&mut run, &mut out)?;
                    out.push_str(text);
                    *state = next;
                }
                // A tool call's header names the function (the JSON body names it again).
                None if *state == InkState::Header => {}
                None => run.push(id as u32),
            }
        }
        flush(&mut run, &mut out)?;
        Ok(out)
    }

    /// Muse Glimmer output from `state` on, as text with plain tags (see [`crate::muse_chat`]); `state`
    /// advances to the end of `ids`.
    pub fn muse_text(&self, ids: &[i32], state: &mut MuseState) -> Result<String> {
        let m = self.muse.as_ref().ok_or_else(|| anyhow!("not a Muse Glimmer checkpoint"))?;
        crate::muse_chat::output_text(ids, &m.ids, state, &|id| m.special(id), &|run| {
            self.tokenizer.decode(run, false).map_err(|e| anyhow!("detokenize: {e}"))
        })
    }

    /// Where the first tool call of an output starts (rewinding there drops it whole).
    pub fn tool_call_start(&self, ids: &[i32], tool_call_token: Option<i32>) -> Option<usize> {
        match &self.muse {
            Some(m) => crate::muse_chat::tool_call_start(ids, &m.ids, &|id| m.special(id), &|run| {
                self.tokenizer.decode(run, false).map_err(|e| anyhow!("detokenize: {e}"))
            }),
            None => ids.iter().position(|&t| Some(t) == tool_call_token),
        }
    }

    /// Whether a rendered prompt ends inside an open reasoning block.
    pub fn opens_thinking(&self, text: &str) -> bool {
        text.ends_with("<think>\n")
            || (self.hy4 && text.ends_with("<think:opensource>"))
            || (self.qwen4 && text.ends_with("<think>"))
    }
}

/// Template variables of the Nemotron-H chat template: thinking off for `enable_thinking: false` or effort
/// "none"; effort "low" or "minimal" sets `low_effort` (the template appends "{reasoning effort: low}" to the
/// last user turn); other efforts keep the template's defaults (thinking on). QUENCH6K_NEM_TRUNCATE_THINKING=1
/// sets `truncate_history_thinking` (earlier turns' reasoning dropped).
pub fn nemotron_vars(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> serde_json::Map<String, Value> {
    let mut v = serde_json::Map::new();
    let off = enable_thinking == Some(false) || matches!(reasoning_effort, Some("none" | "no_think"));
    v.insert("enable_thinking".into(), Value::Bool(!off));
    if !off && matches!(reasoning_effort, Some("low" | "minimal")) {
        v.insert("low_effort".into(), Value::Bool(true));
    }
    if std::env::var("QUENCH6K_NEM_TRUNCATE_THINKING").is_ok_and(|x| x == "1") {
        v.insert("truncate_history_thinking".into(), Value::Bool(true));
    }
    v
}

/// `source` with each remaining `{% generation %}` .. `{% endgeneration %}` tag (any whitespace control)
/// as `{% if true %}` .. `{% endif %}` with the same whitespace control: transformers renders the block's
/// body (the tags only mark the assistant's tokens for training masks).
fn generation_blocks(source: &str) -> String {
    let re = regex::Regex::new(r"\{%(-?)\s*(end)?generation\s*(-?)%\}").expect("pattern");
    re.replace_all(source, |c: &regex::Captures| {
        let body = if c.get(2).is_some() { "endif" } else { "if true" };
        format!("{{%{} {body} {}%}}", &c[1], &c[3])
    })
    .into_owned()
}

/// Muse Glimmer's control-token ids, BOS text and special tokens.
pub struct MuseChat {
    pub ids: crate::muse_chat::Ids,
    pub bos: String,
    special: std::collections::HashSet<i32>,
}

impl MuseChat {
    fn new(tok: &tokenizers::Tokenizer, model_dir: &Path) -> Result<Self> {
        let id = |t: &str| tok.token_to_id(t).map(|i| i as i32).ok_or_else(|| anyhow!("tokenizer has no {t}"));
        let ids = crate::muse_chat::Ids {
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            eom: id("<|eom|>")?,
            eot: id("<|eot|>")?,
            end: id("<|end_of_text|>")?,
        };
        let cfg: Value = std::fs::read(model_dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Value::Null);
        let bos = match &cfg["bos_token"] {
            Value::String(s) => s.clone(),
            v => v["content"].as_str().unwrap_or("<|begin_of_text|>").to_string(),
        };
        let special = tok.get_added_tokens_decoder().iter().filter(|(_, t)| t.special).map(|(&i, _)| i as i32).collect();
        Ok(Self { ids, bos, special })
    }

    /// Whether `id` is a special token (decoded output skips it; the control tokens frame messages).
    pub fn special(&self, id: i32) -> bool {
        self.special.contains(&id)
    }
}

/// Hy4-flash output with its tags in the plain spelling the server parses: `<think>`, `<tool_call>`,
/// `<arg_key>`, `<arg_value>` (the `<tool_calls>` wrapper is dropped).
pub fn hy4_plain_tags(text: &str) -> String {
    if !text.contains(":opensource>") {
        return text.to_string();
    }
    text.replace("<tool_calls:opensource>", "")
        .replace("</tool_calls:opensource>", "")
        .replace(":opensource>", ">")
}

/// Inkling 2 message token ids.
mod ink {
    pub const MESSAGE_MODEL: i32 = 200001;
    pub const TEXT: i32 = 200004;
    pub const THINKING: i32 = 200008;
    pub const END_MESSAGE: i32 = 200010;
    pub const TOOL_JSON: i32 = 200049;
    pub const TOOL_TEXT: i32 = 200057;
}

/// Where an Inkling output stands: outside a message, in a message header (before its content token),
/// or in thinking, text or tool-call content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InkState {
    #[default]
    Outside,
    Header,
    Thinking,
    Text,
    Tool,
}

/// `v` with every object's keys in sorted order.
fn sorted_json(v: &Value) -> Value {
    match v {
        Value::Array(a) => Value::Array(a.iter().map(sorted_json).collect()),
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            let mut m = serde_json::Map::new();
            for k in keys {
                m.insert(k.clone(), sorted_json(&o[k]));
            }
            Value::Object(m)
        }
        other => other.clone(),
    }
}

/// JSON as Python's `json.dumps(v, ensure_ascii=False)` writes it.
/// Qwen4 template variables: reasoning_effort xhigh, high (its default with thinking on), low or off
/// (thinking off). Efforts of other templates map to the nearest: none/minimal to off, medium to high,
/// max to xhigh; thinking off wins over an effort.
fn qwen4_vars(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> serde_json::Map<String, Value> {
    let effort = match (enable_thinking, reasoning_effort) {
        (Some(false), _) | (_, Some("off" | "none" | "minimal")) => Some("off"),
        (_, Some("xhigh" | "max")) => Some("xhigh"),
        (_, Some("high" | "medium")) => Some("high"),
        (_, Some("low")) => Some("low"),
        (_, Some(other)) => Some(other), // the template rejects it with its own message
        (_, None) => None,
    };
    let mut vars = serde_json::Map::new();
    if let Some(e) = effort {
        vars.insert("reasoning_effort".into(), Value::String(e.into()));
    }
    vars
}

fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// Mistral 5's tokenizer (tekken) and the ids of the output's control tokens.
pub struct M5Chat {
    pub tok: crate::tekken::Tekken,
    pub eos: u32,
    pub calls: u32,
    think: u32,
    end_think: u32,
    args: u32,
}

impl M5Chat {
    fn load(path: &Path) -> Result<Self> {
        let tok = crate::tekken::Tekken::load(path)?;
        Ok(Self {
            eos: tok.eos(),
            calls: tok.special("[TOOL_CALLS]")?,
            think: tok.special("[THINK]")?,
            end_think: tok.special("[/THINK]")?,
            args: tok.special("[ARGS]")?,
            tok,
        })
    }

    /// Output ids as text with the plain tags the server parses: `[THINK]` / `[/THINK]` as `<think>` /
    /// `</think>`, each call `[TOOL_CALLS]name[ARGS]{json}` as `<tool_call>\nname[ARGS]{json}\n</tool_call>`
    /// (closed by the next call or the end of the turn); other control tokens dropped. `in_call`: whether the
    /// text starts inside a call; it advances to the end of `ids`.
    pub fn text(&self, ids: &[i32], in_call: &mut bool) -> Result<String> {
        let mut out = String::new();
        let mut run: Vec<u32> = Vec::new();
        let flush = |run: &mut Vec<u32>, out: &mut String| -> Result<()> {
            if !run.is_empty() {
                out.push_str(&self.tok.decode(run, false)?);
                run.clear();
            }
            Ok(())
        };
        for &id in ids {
            let id = id as u32;
            if !self.tok.is_special(id) {
                run.push(id);
                continue;
            }
            flush(&mut run, &mut out)?;
            if id == self.think {
                out.push_str("<think>");
            } else if id == self.end_think {
                out.push_str("</think>");
            } else if id == self.calls {
                if *in_call {
                    out.push_str("\n</tool_call>");
                }
                out.push_str("<tool_call>\n");
                *in_call = true;
            } else if id == self.args {
                out.push_str("[ARGS]");
            } else if id == self.eos && *in_call {
                out.push_str("\n</tool_call>");
                *in_call = false;
            }
        }
        flush(&mut run, &mut out)?;
        Ok(out)
    }
}

/// Incremental detokenization: the text of all ids so far, emitted as new suffixes. A trailing
/// replacement character (an incomplete UTF-8 sequence) is held back until it completes.
#[derive(Default)]
pub struct TextStream {
    ids: Vec<i32>,
    /// Token window decoded per push: ids[prefix..read] were emitted already (their text ends on a
    /// complete character), ids[read..] not yet. Decoding only the window keeps a push O(1) in the
    /// length of the generation.
    prefix: usize,
    read: usize,
    /// Inkling: the output's state at `prefix`.
    ink: InkState,
    /// Mistral 5: whether `prefix` is inside a tool call.
    m5_call: bool,
    /// Muse Glimmer: the output's state at `prefix`.
    muse: MuseState,
}

impl TextStream {
    /// A stream continuing after `ids` (already shown).
    pub fn after(chat: &Chat, ids: &[i32]) -> Result<Self> {
        let prefix = ids.len().saturating_sub(6);
        let mut ink = InkState::Outside;
        if chat.inkling {
            chat.inkling_text(&ids[..prefix], &mut ink)?;
        }
        let mut m5_call = false;
        if let Some(m) = &chat.m5 {
            m.text(&ids[..prefix], &mut m5_call)?;
        }
        let mut muse = MuseState::default();
        if chat.muse.is_some() {
            chat.muse_text(&ids[..prefix], &mut muse)?;
        }
        Ok(Self {
            ids: ids.to_vec(),
            prefix,
            read: ids.len(),
            ink,
            m5_call,
            muse,
        })
    }

    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    /// Appends `id`; returns the text it completes (empty while a character is still incomplete).
    pub fn push(&mut self, chat: &Chat, id: i32) -> Result<String> {
        self.ids.push(id);
        let mut at_read = self.ink;
        let mut call_at_read = self.m5_call;
        let mut muse_at_read = self.muse.clone();
        let (shown, text) = if chat.muse.is_some() {
            let shown = chat.muse_text(&self.ids[self.prefix..self.read], &mut muse_at_read)?;
            (shown, chat.muse_text(&self.ids[self.prefix..], &mut self.muse.clone())?)
        } else if let Some(m) = &chat.m5 {
            let shown = m.text(&self.ids[self.prefix..self.read], &mut call_at_read)?;
            (shown, m.text(&self.ids[self.prefix..], &mut self.m5_call.clone())?)
        } else if chat.inkling {
            let shown = chat.inkling_text(&self.ids[self.prefix..self.read], &mut at_read)?;
            (shown, chat.inkling_text(&self.ids[self.prefix..], &mut self.ink.clone())?)
        } else {
            (
                chat.decode(&self.ids[self.prefix..self.read], true)?,
                chat.decode(&self.ids[self.prefix..], true)?,
            )
        };
        if text.len() <= shown.len()
            || text.ends_with('\u{FFFD}')
            || !text.is_char_boundary(shown.len())
            || !text.starts_with(&shown)
        {
            return Ok(String::new());
        }
        self.prefix = self.read;
        self.read = self.ids.len();
        self.ink = at_read;
        self.m5_call = call_at_read;
        self.muse = muse_at_read;
        Ok(text[shown.len()..].to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model directory named by environment variable `var` when it has a tokenizer (the test is
    /// skipped otherwise).
    fn test_model(var: &str) -> Option<std::path::PathBuf> {
        let dir = std::path::PathBuf::from(std::env::var_os(var)?);
        dir.join("tokenizer.json").exists().then_some(dir)
    }

    /// Streaming a generation token by token yields exactly its full decode (multi-byte characters
    /// split across tokens included).
    #[test]
    fn text_stream_matches_full_decode() {
        let Some(dir) = test_model("QUENCH6K_TEST_QWEN") else {
            return;
        };
        let chat = Chat::load(&dir, None).unwrap();
        let text = "Hello, wörld! 你好，世界。 🦀🚀 emoji ZWJ 👩‍💻 and code:\n```rust\nfn main() { println!(\"ok\"); }\n```\n".repeat(20);
        let ids = chat.encode_plain(&text).unwrap();
        let mut stream = TextStream::default();
        let mut out = String::new();
        for &id in &ids {
            out += &stream.push(&chat, id).unwrap();
        }
        assert_eq!(out, chat.decode(&ids, true).unwrap());
        // Continuing after a prefix.
        let half = ids.len() / 2;
        let mut stream = TextStream::after(&chat, &ids[..half]).unwrap();
        let mut rest = String::new();
        for &id in &ids[half..] {
            rest += &stream.push(&chat, id).unwrap();
        }
        assert_eq!(
            chat.decode(&ids[..half], true).unwrap() + &rest,
            chat.decode(&ids, true).unwrap()
        );
    }
    #[test]
    fn nemotron_template_vars() {
        let on = nemotron_vars(None, None);
        assert_eq!(on.get("enable_thinking"), Some(&Value::Bool(true)));
        assert!(on.get("low_effort").is_none());
        assert_eq!(nemotron_vars(Some(false), None).get("enable_thinking"), Some(&Value::Bool(false)));
        assert_eq!(nemotron_vars(None, Some("none")).get("enable_thinking"), Some(&Value::Bool(false)));
        assert_eq!(nemotron_vars(None, Some("low")).get("low_effort"), Some(&Value::Bool(true)));
        assert!(nemotron_vars(None, Some("high")).get("low_effort").is_none());
    }

    /// The Nemotron-H template renders conversations with tool calls in the form the server parses, with
    /// thinking on, off and at low effort.
    #[test]
    fn nemotron_template_renders() {
        let Some(dir) = test_model("QUENCH6K_TEST_NEMOTRON") else {
            return;
        };
        let chat = Chat::load(&dir, None).unwrap();
        assert!(chat.nemotron && !chat.hy4 && !chat.inkling);
        let msgs = serde_json::json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Aarhus?"},
            {"role": "assistant", "content": "", "reasoning_content": "Use the tool.",
             "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Aarhus\"}"}}]},
            {"role": "tool", "content": "12 C"},
            {"role": "user", "content": "Thanks"}
        ]);
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Weather now",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let text = chat.render(&msgs, Some(&tools), None, None).unwrap();
        assert!(text.starts_with("<|im_start|>system\nBe brief.\n\n# Tools"), "{text}");
        assert!(text.contains("<tool_call>\n<function=weather>\n<parameter=city>\nAarhus\n</parameter>\n</function>\n</tool_call>\n<|im_end|>"), "{text}");
        assert!(text.contains("<think>\nUse the tool.\n</think>"), "{text}");
        assert!(text.contains("<|im_start|>user\n<tool_response>\n12 C\n</tool_response>\n<|im_end|>"), "{text}");
        assert!(text.ends_with("<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>\n"), "{text}");
        let off = chat.render(&msgs, None, Some(false), None).unwrap();
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"), "{off}");
        assert!(chat.opens_thinking(&text) && !chat.opens_thinking(&off));
        let low = chat.render(&msgs, None, None, Some("low")).unwrap();
        assert!(low.contains("Thanks\n\n{reasoning effort: low}<|im_end|>"), "{low}");
        let ids = chat.encode(&text).unwrap();
        assert_eq!(chat.decode(&ids, false).unwrap(), text);
        for t in ["<|im_end|>"] {
            assert!(chat.stop_tokens.contains(&chat.token_id(t).unwrap()), "{t} stops generation");
        }
    }

    /// The Qwen4 compatibility template renders conversations with tool calls in the form the server
    /// parses (as transformers renders it), with each thinking setting.
    #[test]
    fn qwen4_template_renders() {
        let Some(dir) = std::env::var_os("QUENCH6K_TEST_QWEN4").map(std::path::PathBuf::from) else {
            return;
        };
        let chat = Chat::load(&dir, None).unwrap();
        assert!(chat.qwen4 && !chat.nemotron && !chat.hy4 && !chat.inkling);
        let msgs = serde_json::json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Århus?"},
            {"role": "assistant", "content": "", "reasoning_content": "Use the tool.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Århus\", \"days\": 2}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "12 C"},
            {"role": "user", "content": "Thanks"}
        ]);
        let tools = serde_json::json!([{"type": "function", "function": {"name": "weather", "description": "Weather now",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let text = chat.render(&msgs, Some(&tools), None, None).unwrap();
        let want = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to \
            assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
            {\"function\": {\"description\": \"Weather now\", \"name\": \"weather\", \"parameters\": {\"properties\": {\"city\": \
            {\"type\": \"string\"}}, \"required\": [\"city\"], \"type\": \"object\"}}, \"type\": \"function\"}\n</tools>\n\n\
            If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n\
            <parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
            <|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWeather in Århus?<|im_end|>\n\
            <|im_start|>assistant\n<think>Use the tool.</think><tool_call>\n<function=weather>\n<parameter=city>\nÅrhus\n\
            </parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
            <|im_start|>tool\n12 C\n<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>";
        assert_eq!(text, want);
        let off = chat.render(&msgs, None, Some(false), None).unwrap();
        assert!(off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"), "{off}");
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"), "{off}");
        assert!(chat.opens_thinking(&text) && !chat.opens_thinking(&off));
        for (effort, set) in [("low", "low"), ("medium", "high"), ("xhigh", "xhigh"), ("none", "off")] {
            let t = chat.render(&msgs, None, None, Some(effort)).unwrap();
            assert!(t.starts_with(&format!("<|im_start|>system\nReasoning effort is set to {set}.")), "{effort}: {t}");
        }
        let ids = chat.encode(&text).unwrap();
        assert_eq!(chat.decode(&ids, false).unwrap(), text);
        // The reasoning and tool-call tags survive decoding without special tokens (the server parses them).
        let out = chat.encode("Use it.</think><tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>").unwrap();
        assert_eq!(chat.decode(&out, true).unwrap(), "Use it.</think><tool_call>\n<function=f>\n</function>\n</tool_call>");
        for t in ["<|im_end|>", "<|endoftext|>"] {
            assert!(chat.stop_tokens.contains(&chat.token_id(t).unwrap()), "{t} stops generation");
        }
    }

    /// Inkling's message tokens decode to the plain tags, and streaming yields the same text.
    #[test]
    fn inkling_output_maps_to_plain_tags() {
        let Some(dir) = test_model("QUENCH6K_TEST_INKLING") else {
            return;
        };
        let chat = Chat::load(&dir, None).unwrap();
        assert!(chat.inkling);
        let text = "<|message_model|><|content_thinking|>Need weather.<|end_message|><|message_model|><|content_text|>Checking.<|end_message|>\
                    <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Århus\"}}<|end_message|>\
                    <|content_model_end_sampling|>";
        let ids = chat.encode_plain(text).unwrap();
        let want = "<think>Need weather.</think>Checking.<tool_call>\n{\"name\":\"get_weather\",\"args\":{\"city\":\"Århus\"}}\n</tool_call>";
        assert_eq!(chat.decode(&ids, true).unwrap(), want);
        let mut stream = TextStream::default();
        let mut out = String::new();
        for &id in &ids {
            out += &stream.push(&chat, id).unwrap();
        }
        assert_eq!(out, want);
        let half = ids.len() / 2;
        let mut stream = TextStream::after(&chat, &ids[..half]).unwrap();
        let mut rest = String::new();
        for &id in &ids[half..] {
            rest += &stream.push(&chat, id).unwrap();
        }
        assert_eq!(chat.decode(&ids[..half], true).unwrap() + &rest, want);
    }

}
