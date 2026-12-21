//! Muse Glimmer 1.5 in the server: requests rendered by the checkpoint's chat template over the request
//! as sent ([`render`]; the format and its output parsing are in [`crate::muse_chat`]).

use std::sync::Arc;

use quench6k_engine::session::ImageInput;

use crate::chat::Chat;
use crate::mistral5_chat::Json;

/// The bytes of an image part's URL (a base64 data URL; the server fetches no URLs).
pub(super) type Fetch<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, String>;

/// Whether a message content part is an image or a video.
fn is_media(part: &Json) -> bool {
    matches!(
        part.get("type").and_then(Json::as_str),
        Some("image" | "input_image" | "image_url" | "video" | "input_video" | "video_url")
    )
}

/// The media parts of the request's messages, in prompt order.
fn media_parts(body: &Json) -> Vec<&Json> {
    body.get("messages")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| m.get("content").and_then(Json::as_array))
        .flatten()
        .filter(|p| is_media(p))
        .collect()
}

/// A chat request (`body`: as sent, key order kept) rendered by the template into prompt ids, with the
/// reasoning effort (None: the template's default) and thinking off as [`crate::muse_chat::effort`]
/// maps them.
///
/// Images: the template writes one `<|patch|>` per image part; the vision stage expands each into the
/// image's rows (`<|image_start|>`, patch tokens, `<|image_end|>`) and returns one [`ImageInput`] per
/// image here, from the parts' bytes (`fetch`). Until then a request with image or video parts fails.
pub(super) fn render(
    chat: &Chat,
    body: &Json,
    effort: Option<&str>,
    thinking_off: bool,
    _vision: bool,
    _fetch: Fetch<'_>,
) -> Result<(Vec<i32>, Vec<Arc<ImageInput>>), String> {
    if !matches!(body, Json::Object(_)) {
        return Err("the request must be a JSON object".into());
    }
    if !media_parts(body).is_empty() {
        return Err("image and video inputs are not supported for this model yet".into());
    }
    let text = chat.render_muse(body, effort, thinking_off).map_err(|e| format!("chat template: {e:#}"))?;
    let ids = chat.encode(&text).map_err(|e| format!("{e:#}"))?;
    Ok((ids, Vec::new()))
}

/// Tests need QUENCH6K_TEST_MUSE (the model directory) and the vLLM chat fixtures
/// (QUENCH6K_TEST_MUSE_CHAT, else QUENCH6K_TEST_MUSE_ORACLE/chat); skipped otherwise.
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::super::{Seg, Segmenter, validate_calls};
    use super::*;
    use crate::chat::TextStream;
    use crate::muse_chat::tests::{chat, chat_fixtures, ids_of, read_json};

    fn json_value(v: &Json) -> Value {
        serde_json::from_str(&v.dumps()).unwrap()
    }

    /// The text of a parsed field (None and null as empty).
    fn text_of(v: Option<&Json>) -> String {
        v.and_then(Json::as_str).unwrap_or("").to_string()
    }

    /// vLLM's completions (served with its muse_glimmer reasoning and tool parsers) through the server's
    /// output path, token by token: the reasoning, content and tool calls equal vLLM's parsed message;
    /// the streamed pieces add up to the same; the tool calls pass the server's validation.
    #[test]
    fn vllm_completions_parse_alike() {
        let (Some(chat), Some(dir)) = (chat(), chat_fixtures()) else { return };
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
        files.sort();
        let (mut n, mut calls_seen) = (0, 0);
        for f in files {
            let c = read_json(&f);
            let (Some(req), Some(done), Some(msg)) = (c.get("request"), c.get("completion_token_ids"), c.get("message")) else { continue };
            let name = c.get("name").and_then(Json::as_str).unwrap_or("?").to_string();
            let tools = req.get("tools").map(json_value);
            let ids = ids_of(done);
            let mut seg = Segmenter::new(false);
            seg.muse = true;
            let mut stream = TextStream::default();
            let (mut reasoning, mut content) = (String::new(), String::new());
            for &id in &ids {
                let piece = stream.push(chat, id).unwrap();
                for s in seg.feed(&piece, &[]) {
                    match s {
                        Seg::Reasoning(t) => reasoning += &t,
                        Seg::Content(t) => content += &t,
                        _ => {}
                    }
                }
            }
            let (r, cont, calls) = crate::muse_chat::parse_output(&seg.text, tools.as_ref());
            content += &seg.tail(&cont).unwrap_or_default();
            assert_eq!(r.as_deref().unwrap_or(""), text_of(msg.get("reasoning")), "{name}: reasoning");
            assert_eq!(cont, text_of(msg.get("content")), "{name}: content");
            assert_eq!(reasoning, r.clone().unwrap_or_default(), "{name}: streamed reasoning");
            assert_eq!(content, cont, "{name}: streamed content");
            let want: Vec<&Json> = msg.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]).iter().collect();
            assert_eq!(calls.len(), want.len(), "{name}: tool calls");
            for (a, b) in calls.iter().zip(&want) {
                let f = b.get("function").unwrap();
                assert_eq!(a["name"].as_str(), f.get("name").and_then(Json::as_str), "{name}");
                assert_eq!(a["arguments"].as_str(), f.get("arguments").and_then(Json::as_str), "{name}");
            }
            if let Some(t) = &tools {
                assert!(validate_calls(&seg.text, t).is_ok(), "{name}: {:?}", validate_calls(&seg.text, t));
            }
            eprintln!("{name:22} reasoning {:5} B, content {:5} B, {} calls: as vLLM", r.map_or(0, |r| r.len()), cont.len(), calls.len());
            calls_seen += calls.len();
            n += 1;
        }
        eprintln!("{n} completions parse as vLLM's ({calls_seen} tool calls)");
        assert!(n > 0);
    }

    /// Image parts are refused until the vision stage; text requests render.
    #[test]
    fn media_refused_for_now() {
        let Some(chat) = chat() else { return };
        let fetch = |_: &str| -> Result<Vec<u8>, String> { Err("no".into()) };
        let body = crate::mistral5_chat::pyjson::parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}, {"type": "text", "text": "What is it?"}]}]}"#,
        )
        .unwrap();
        assert!(render(chat, &body, Some("low"), false, true, &fetch).unwrap_err().contains("not supported"));
        let body = crate::mistral5_chat::pyjson::parse(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
        let (ids, images) = render(chat, &body, Some("low"), false, true, &fetch).unwrap();
        assert!(images.is_empty() && ids[0] == 200000);
    }
}
