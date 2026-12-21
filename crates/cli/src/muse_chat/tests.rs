//! Muse Glimmer chat format checks. Tests that need the checkpoint's tokenizer and template run when
//! QUENCH6K_TEST_MUSE names the model directory and are skipped otherwise; QUENCH6K_TEST_MUSE_FIXTURES:
//! the stage 0 fixtures (renders.json, <fixture>/request.json and prompt.json, made with transformers);
//! QUENCH6K_TEST_MUSE_ORACLE: the vLLM oracle (chat/<name>.json from `vllm serve` with its muse_glimmer
//! parsers). The server-path checks of streamed output against vLLM's parsed messages are in
//! serve/muse.rs.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::*;
use crate::chat::{Chat, TextStream};

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from)
}

pub(crate) fn chat() -> Option<&'static Chat> {
    static CHAT: OnceLock<Option<Chat>> = OnceLock::new();
    CHAT.get_or_init(|| {
        let dir = env_dir("QUENCH6K_TEST_MUSE")?;
        let c = Chat::load(&dir, None).expect("Muse chat");
        assert!(c.muse.is_some());
        Some(c)
    })
    .as_ref()
}

pub(crate) fn read_json(path: &Path) -> Json {
    pyjson::parse(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).expect("JSON")
}

pub(crate) fn ids_of(v: &Json) -> Vec<i32> {
    v.as_array()
        .expect("ids")
        .iter()
        .map(|x| match x {
            Json::Int(s) => s.parse().expect("id"),
            _ => panic!("id"),
        })
        .collect()
}

fn with(body: &Json, key: &str, value: Json) -> Json {
    let Json::Object(o) = body else { panic!("object") };
    let mut o: Vec<(String, Json)> = o.iter().filter(|(k, _)| k != key).cloned().collect();
    o.push((key.to_string(), value));
    Json::Object(o)
}

/// Every template case of renders.json (rendered by transformers) renders to the same text and ids, and
/// the cases the template rejects fail with its message.
#[test]
fn renders_match_transformers() {
    let (Some(chat), Some(dir)) = (chat(), env_dir("QUENCH6K_TEST_MUSE_FIXTURES")) else { return };
    let cases = read_json(&dir.join("renders.json"));
    let (mut texts, mut errors) = (0, 0);
    for case in cases.as_array().unwrap() {
        let name = case.get("name").and_then(Json::as_str).unwrap();
        let kwargs = case.get("template_kwargs").unwrap();
        // The template's own effort values, without the server's mapping.
        let effort = kwargs.get("reasoning_effort").and_then(Json::as_str);
        let Json::Object(kw) = kwargs else { panic!("kwargs") };
        let kw = Json::Object(kw.iter().filter(|(k, _)| k != "reasoning_effort").cloned().collect());
        let body = with(case.get("request").unwrap(), "chat_template_kwargs", kw);
        let got = chat.render_muse(&body, effort, false);
        match case.get("error").and_then(Json::as_str) {
            Some(err) => {
                let e = format!("{:#}", got.expect_err(name));
                let want = err.trim_start_matches("TemplateError: ");
                assert!(e.contains(want), "{name}: {e}");
                errors += 1;
            }
            None => {
                let text = got.unwrap_or_else(|e| panic!("{name}: {e:#}"));
                let want = case.get("text").and_then(Json::as_str).unwrap();
                assert_eq!(text, want, "{name}");
                assert_eq!(chat.encode(&text).unwrap(), ids_of(case.get("ids").unwrap()), "{name}: ids");
                texts += 1;
            }
        }
    }
    eprintln!("renders.json: {texts} renders and {errors} errors match transformers");
    assert_eq!(texts + errors, 43);
}

/// The fixtures' prompts (transformers' template ids; the think-off fixture adds an answer header after
/// them) render to the same ids through the server's path (request as sent, its effort mapped).
#[test]
fn fixture_prompts_match() {
    let (Some(chat), Some(dir)) = (chat(), env_dir("QUENCH6K_TEST_MUSE_FIXTURES")) else { return };
    let mut n = 0;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("prompt.json").exists()).collect();
    dirs.sort();
    for d in dirs {
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let body = read_json(&d.join("request.json"));
        let prompt = read_json(&d.join("prompt.json"));
        let want = ids_of(prompt.get("prompt_ids").unwrap());
        // The template's part (think-off: before the answer header the fixture appends).
        let template = prompt.get("template_ids").map(ids_of).unwrap_or_else(|| want.clone());
        assert_eq!(template[..], want[..template.len()]);
        let (e, off) = effort(body.get("reasoning_effort").and_then(Json::as_str), None).unwrap();
        let text = chat.render_muse(&body, e, off).unwrap();
        let ids = chat.encode(&text).unwrap();
        assert!(ids == template, "{name}: prompt ids differ");
        eprintln!("{name:22} {:7} ids match", ids.len());
        n += 1;
    }
    assert_eq!(n, 22);
}

/// The chat fixtures' directory: QUENCH6K_TEST_MUSE_CHAT, else the oracle's chat/.
pub(crate) fn chat_fixtures() -> Option<PathBuf> {
    env_dir("QUENCH6K_TEST_MUSE_CHAT").or_else(|| env_dir("QUENCH6K_TEST_MUSE_ORACLE").map(|d| d.join("chat")))
}

/// The vLLM server's prompts of the chat fixtures (text only) through the server's path.
#[test]
fn vllm_server_prompts_match() {
    let (Some(chat), Some(dir)) = (chat(), chat_fixtures()) else { return };
    let mut n = 0;
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    files.sort();
    for f in files {
        let c = read_json(&f);
        let (Some(body), Some(want)) = (c.get("request"), c.get("prompt_token_ids")) else { continue };
        let name = c.get("name").and_then(Json::as_str).unwrap_or("?").to_string();
        if name.starts_with("vision") {
            continue; // images: the vision stage
        }
        let (e, off) = effort(body.get("reasoning_effort").and_then(Json::as_str), None).unwrap();
        let ids = chat.encode(&chat.render_muse(body, e, off).unwrap()).unwrap();
        assert!(ids == ids_of(want), "{name}: prompt ids differ from vLLM's");
        n += 1;
    }
    eprintln!("{n} vLLM server prompts match");
    assert!(n > 0);
}

#[test]
fn efforts_map() {
    assert_eq!(effort(None, None), Ok((None, false)));
    assert_eq!(effort(Some("low"), None), Ok((Some("low"), false)));
    assert_eq!(effort(Some("medium"), None), Ok((Some("medium"), false)));
    assert_eq!(effort(Some("high"), None), Ok((Some("high"), false)));
    assert_eq!(effort(Some("xhigh"), None), Ok((Some("xhigh"), false)));
    assert_eq!(effort(Some("max"), None), Ok((Some("xhigh"), false)));
    assert_eq!(effort(Some("none"), None), Ok((Some("low"), true)));
    assert_eq!(effort(Some("minimal"), None), Ok((Some("low"), true)));
    assert_eq!(effort(Some("high"), Some(false)), Ok((Some("low"), true)));
    assert_eq!(effort(None, Some(false)), Ok((Some("low"), true)));
    assert_eq!(effort(None, Some(true)), Ok((None, false)));
    assert!(effort(Some("huge"), None).is_err());
}

/// Thinking off: the generation prompt, an empty closed reasoning message, the next header; the
/// "Reasoning strength" is low's.
#[test]
fn thinking_off_renders() {
    let Some(chat) = chat() else { return };
    let body = pyjson::parse(r#"{"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"current_date": ""}}"#).unwrap();
    let (e, off) = effort(Some("none"), None).unwrap();
    let text = chat.render_muse(&body, e, off).unwrap();
    assert!(text.contains("Reasoning strength: 8."), "{text}");
    assert!(text.ends_with("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant"), "{text}");
    let ids = chat.encode(&text).unwrap();
    // The prefix-reuse boundary is the assistant turn's start (the history of the next request has no
    // empty reasoning message).
    let b = chat.boundaries(&ids);
    assert_eq!(chat.decode(&ids[b[0]..], false).unwrap(), "<|start|>assistant to=self<|message|><|eom|><|start|>assistant");
    // Without a date, no "Current date" line; with today's (strftime_now), one.
    assert!(!text.contains("Current date"));
    let body = pyjson::parse(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
    let text = chat.render_muse(&body, None, false).unwrap();
    assert!(text.contains(&format!("Current date: {}.", strftime_now("%Y-%m-%d"))), "{text}");
    assert!(text.contains("Reasoning strength: 512."));
}

/// Long conversations encode in segments split at `<|start|>` (cached); the segments' ids equal the
/// whole text's.
#[test]
fn segmented_encoding_matches() {
    let Some(chat) = chat() else { return };
    let mut msgs = Vec::new();
    for i in 0..40 {
        msgs.push(format!(r#"{{"role": "user", "content": "Question {i}: æøå 🦀 {}"}}"#, "word ".repeat(20)));
        msgs.push(format!(r#"{{"role": "assistant", "content": "Answer {i}.", "reasoning_content": "Think {i}."}}"#));
    }
    msgs.push(r#"{"role": "user", "content": "Last"}"#.into());
    let body = pyjson::parse(&format!(r#"{{"messages": [{}], "chat_template_kwargs": {{"current_date": "2026-12-01"}}}}"#, msgs.join(", "))).unwrap();
    let text = chat.render_muse(&body, Some("low"), false).unwrap();
    assert!(text.len() > 4096);
    let ids = chat.encode(&text).unwrap();
    let whole = chat.tokenizer_ids(&text);
    assert_eq!(ids, whole);
    // Again (from the cache).
    assert_eq!(chat.encode(&text).unwrap(), whole);
}

// ---------------------------------------------------------------------------------------------------------
// Output.

fn tools() -> Value {
    serde_json::from_str(
        r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "days": {"type": "integer"}, "hours": {"type": ["integer", "string"]}, "note": {"type": ["string", "null"]},
            "tags": {"type": "array"}, "opts": {"type": "object"}, "exact": {"type": "boolean"},
            "code": {"type": "string"}}, "required": ["city"]}}},
           {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}},
           {"type": "namespace", "name": "files", "tools": [{"name": "read_file", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}}]}]"#,
    )
    .unwrap()
}

fn invoke(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
    for (k, v) in params {
        s += &format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
    }
    s + "</atem:invoke>\n</atem:function_calls>"
}

/// Parameter values typed by the declared schema: strings kept as written (even when they read as
/// JSON), other types read as JSON, mixed types by the JSON reading when it fits.
#[test]
fn schema_typing() {
    let t = tools();
    let body = invoke(
        "get_weather",
        &[
            ("city", "123"),
            ("unit", "celsius"),
            ("days", "3"),
            ("hours", "12"),
            ("note", "null"),
            ("tags", r#"["a", "b"]"#),
            ("opts", r#"{"z": 1, "a": 2}"#),
            ("exact", "true"),
            ("code", "print(\"hi\")\n  x = {\"a\": 1}\n"),
            ("extra", "4.50"),
            ("free", "not json"),
        ],
    );
    let calls = parse_atem(&body, Some(&t));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(
        calls[0].1.dumps(),
        r#"{"city": "123", "unit": "celsius", "days": 3, "hours": 12, "note": null, "tags": ["a", "b"], "opts": {"z": 1, "a": 2}, "exact": true, "code": "print(\"hi\")\n  x = {\"a\": 1}\n", "extra": 4.5, "free": "not json"}"#
    );
    // A string where the schema says integer stays text (the server's validation reports it).
    let calls = parse_atem(&invoke("get_weather", &[("city", "Oslo"), ("days", "three"), ("hours", "soon")]), Some(&t));
    assert_eq!(calls[0].1.dumps(), r#"{"city": "Oslo", "days": "three", "hours": "soon"}"#);
    // Without tools: JSON when it reads as JSON (vLLM's Glimmer parser).
    let calls = parse_atem(&invoke("f", &[("a", "123"), ("b", "x")]), None);
    assert_eq!(calls[0].1.dumps(), r#"{"a": 123, "b": "x"}"#);
    // Namespace members by their full name.
    let calls = parse_atem(&invoke("files.read_file", &[("path", "007"), ("lines", "10")]), Some(&t));
    assert_eq!(calls[0].1.dumps(), r#"{"path": "007", "lines": 10}"#);
    // A repeated parameter keeps its first place and its last value; an unterminated invoke is no call.
    let calls = parse_atem(&format!("{}<atem:invoke name=\"get_time\">", invoke("get_weather", &[("city", "A"), ("days", "1"), ("city", "B")])), Some(&t));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1.dumps(), r#"{"city": "B", "days": 1}"#);
}

#[test]
fn tool_names_normalize() {
    let declared: Vec<String> = ["get_weather", "files.read_file", "calendar.get"].iter().map(|s| s.to_string()).collect();
    assert_eq!(tool_name("get_weather", &declared), "get_weather");
    assert_eq!(tool_name("get_weather.get_weather", &declared), "get_weather");
    assert_eq!(tool_name("get_weather.city", &declared), "get_weather");
    assert_eq!(tool_name("get_weather.", &declared), "get_weather");
    assert_eq!(tool_name("files.read_file", &declared), "files.read_file");
    assert_eq!(tool_name("weather.get", &declared), "weather.get");
    assert_eq!(tool_name("other", &declared), "other");
    let with_sibling: Vec<String> = ["get_weather", "get_weather.temperature"].iter().map(|s| s.to_string()).collect();
    assert_eq!(tool_name("get_weather.fetch", &with_sibling), "get_weather.fetch");
    assert_eq!(tool_name("get_weather.get_weather", &with_sibling), "get_weather");
}

/// Encodes `text` (control tokens included), then streams it token by token: the streamed text equals
/// the whole output's, never shows a header or a control token, and continuing after any prefix (a
/// tool-call retry) gives the same text.
fn stream_all(chat: &Chat, text: &str) -> (Vec<i32>, String) {
    let ids = chat.encode(text).unwrap();
    let whole = chat.decode(&ids, true).unwrap();
    let mut stream = TextStream::default();
    let mut out = String::new();
    for &id in &ids {
        let piece = stream.push(chat, id).unwrap();
        for bad in ["<|", "to=", "assistant"] {
            assert!(!piece.contains(bad) || whole.contains(bad), "{bad:?} leaked in {piece:?} of {text:?}");
        }
        out += &piece;
    }
    assert_eq!(out, whole, "{text:?}");
    // A retry continues after a control token (a character never spans one).
    let cuts: Vec<usize> = (1..ids.len()).filter(|&i| chat.muse.as_ref().unwrap().special(ids[i])).collect();
    for cut in cuts {
        let mut s = TextStream::after(chat, &ids[..cut]).unwrap();
        let mut rest = String::new();
        for &id in &ids[cut..] {
            rest += &s.push(chat, id).unwrap();
        }
        assert_eq!(chat.decode(&ids[..cut], true).unwrap() + &rest, whole, "cut {cut} of {text:?}");
    }
    (ids, whole)
}

#[test]
fn output_to_plain_tags() {
    let Some(chat) = chat() else { return };
    let t = tools();
    // Reasoning, commentary, two parallel calls.
    let call1 = invoke("get_weather", &[("city", "Copenhagen"), ("unit", "celsius")]);
    let call2 = invoke("get_weather", &[("city", "Oslo")]);
    let out = format!(
        " to=self<|message|>Need both.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
         <|start|>assistant to=get_weather<|message|>{call1}<|eom|><|start|>assistant to=get_weather<|message|>{call2}<|eot|>"
    );
    let (ids, text) = stream_all(chat, &out);
    assert_eq!(text, format!("<think>Need both.</think>Checking.<tool_call>\n{call1}\n</tool_call><tool_call>\n{call2}\n</tool_call>"));
    let (r, c, calls) = parse_output(&text, Some(&t));
    assert_eq!(r.as_deref(), Some("Need both."));
    assert_eq!(c, "Checking.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["arguments"], r#"{"city": "Copenhagen", "unit": "celsius"}"#);
    assert_eq!(calls[1]["arguments"], r#"{"city": "Oslo"}"#);
    // The first call starts at its <|start|>.
    let at = chat.tool_call_start(&ids, None).unwrap();
    assert_eq!(chat.decode(&ids[at..at + 1], false).unwrap(), "<|start|>");
    assert!(chat.decode(&ids[..at], false).unwrap().ends_with("Checking.<|eom|>"));

    // Two reasoning messages join with a newline; a developer message is dropped.
    let (_, text) = stream_all(chat, " to=self<|message|>A<|eom|><|start|>assistant to=developer<|message|>hidden<|eom|><|start|>assistant to=self<|message|>B<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>");
    assert_eq!(parse_output(&text, None), (Some("A\nB".into()), "Done.".into(), vec![]));

    // The known defect: a reasoning block left open, then a bare tool header in it; and a first header
    // that is a tool call. The ` to=NAME` never shows as reasoning.
    let (ids, text) = stream_all(chat, &format!(" to=self<|message|>Need the time to=get_time<|message|>{}<|eot|>", invoke("get_time", &[])));
    assert_eq!(text, format!("<think>Need the time</think><tool_call>\n{}\n</tool_call>", invoke("get_time", &[])));
    let at = chat.tool_call_start(&ids, None).unwrap();
    assert_eq!(chat.decode(&ids[..at], false).unwrap(), " to=self<|message|>Need the time");
    let (_, text) = stream_all(chat, &format!(" to=get_time<|message|>{}<|eot|>", invoke("get_time", &[])));
    assert!(text.starts_with("<tool_call>"));
    let (r, c, calls) = parse_output(&text, Some(&t));
    assert_eq!((r, c.as_str(), calls.len()), (None, "", 1));
    assert_eq!(calls[0]["arguments"], "{}");

    // Text that looks like a header but is not one is shown (held back only until it is known).
    let (_, text) = stream_all(chat, " to=self<|message|>I want to go to=the shop and to\nthe park, to= x<|eom|><|start|>assistant to=user<|message|>ok to<|eot|>");
    assert_eq!(text, "<think>I want to go to=the shop and to\nthe park, to= x</think>ok to");
    // A header split from the white space before it.
    let ids: Vec<i32> = [" to=self", "<|message|>", "Need it ", "to", "=get", "_time", "<|message|>"]
        .iter()
        .flat_map(|t| chat.encode(t).unwrap())
        .chain(chat.encode(&format!("{}<|eot|>", invoke("get_time", &[]))).unwrap())
        .collect();
    let mut stream = TextStream::default();
    let mut text = String::new();
    for &id in &ids {
        text += &stream.push(chat, id).unwrap();
        assert!(!text.contains("to="), "{text:?}");
    }
    assert_eq!(text, chat.decode(&ids, true).unwrap());
    assert!(text.starts_with("<think>Need it</think><tool_call>"), "{text:?}");
    // A bare reply without any header is content.
    let (_, text) = stream_all(chat, "Hello there.<|eot|>");
    assert_eq!(text, "Hello there.");
    // A namespace call and a doubled name.
    let (_, text) = stream_all(chat, &format!(" to=files.read_file<|message|>{}<|eom|><|start|>assistant to=get_weather.get_weather<|message|>{}<|eot|>", invoke("files.read_file", &[("path", "a.md")]), invoke("get_weather.get_weather", &[("city", "Rome")])));
    let (_, _, calls) = parse_output(&text, Some(&t));
    assert_eq!(calls[0]["name"], "files.read_file");
    assert_eq!(calls[1]["name"], "get_weather");
    // Cut off inside a reasoning message: the reasoning so far.
    let (_, text) = stream_all(chat, " to=self<|message|>Still thinking about it");
    assert_eq!(parse_output(&text, None), (Some("Still thinking about it".into()), String::new(), vec![]));
    // Multi-byte characters split across tokens.
    let (_, text) = stream_all(chat, " to=self<|message|>Æblegrød 🦀🚀 👩‍💻<|eom|><|start|>assistant to=user<|message|>日本語 🙂👍🏽<|eot|>");
    assert_eq!(text, "<think>Æblegrød 🦀🚀 👩‍💻</think>日本語 🙂👍🏽");
}
