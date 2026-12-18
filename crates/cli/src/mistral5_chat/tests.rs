//! Checks against mistral_common 2.0 renderings (tests/mistral5_chat.json, made by
//! tools/ref/mistral5_chat_fixtures.py). Tests that need the checkpoint's tekken.json run when
//! QUENCH6K_TEST_MISTRAL5 names the model directory and are skipped otherwise. Optional:
//! QUENCH6K_TEST_MISTRAL5_FIXTURES (the oracle fixtures of tools/ref/mistral5_fixtures.py),
//! QUENCH6K_TEST_MISTRAL5_ORACLE (the fork's oracle outputs), QUENCH6K_TEST_TEKKEN_FUZZ (a
//! --fuzz-out file of the fixture script).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::output::{self, Event, OutputParser};
use super::pyjson::{self, Json};
use super::*;
use crate::tekken::{ImageConfig, StreamDecoder, Tekken};

fn tokenizer() -> Option<&'static Tekken> {
    static TOK: OnceLock<Option<Tekken>> = OnceLock::new();
    TOK.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("QUENCH6K_TEST_MISTRAL5")?);
        let path = crate::tekken::tokenizer_path(&dir);
        path.exists().then(|| Tekken::load(&path).expect("tekken.json"))
    })
    .as_ref()
}

fn fixtures() -> &'static Json {
    static FX: OnceLock<Json> = OnceLock::new();
    FX.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mistral5_chat.json");
        pyjson::parse(&std::fs::read_to_string(path).expect("fixture file")).expect("fixture JSON")
    })
}

fn ids_of(v: &Json) -> Vec<u32> {
    v.as_array()
        .expect("ids")
        .iter()
        .map(|x| match x {
            Json::Int(s) => s.parse().expect("id"),
            _ => panic!("id"),
        })
        .collect()
}

/// Fixture images are `{"type": "image", "width": W, "height": H}`.
fn sized_image(p: &Json) -> Result<ImageSize> {
    let dim = |k: &str| match p.get(k) {
        Some(Json::Int(s)) => s.parse::<u32>().map_err(|e| anyhow!("{k}: {e}")),
        _ => bail!("image part without {k}"),
    };
    Ok(ImageSize { width: dim("width")?, height: dim("height")? })
}

const CFG: ImageConfig = ImageConfig { patch: 14, max_size: 1540, merge: 2 };

#[test]
fn image_grids() {
    let g = |w, h| image_grid(CFG, ImageSize { width: w, height: h });
    assert_eq!(g(640, 480), (23, 18));
    assert_eq!(g(1540, 1036), (55, 37));
    assert_eq!(g(700, 2400), (17, 55)); // resized to 449 x 1540
    assert_eq!(g(1, 1), (1, 1));
    assert_eq!(g(28, 28), (1, 1));
    assert_eq!(g(29, 29), (2, 2));
    assert_eq!(g(3000, 10), (55, 1)); // 1540 x 5
    assert_eq!(g(3081, 1541), (55, 28)); // 1541 / (3081/1540) = 770.25 -> 770
}

#[test]
fn texts_encode_and_decode_exactly() {
    let Some(tok) = tokenizer() else { return };
    let mut n = 0;
    for t in fixtures().get("texts").unwrap().as_array().unwrap() {
        let text = t.get("text").unwrap().as_str().unwrap();
        let want = ids_of(t.get("ids").unwrap());
        assert_eq!(tok.encode(text), want, "{text:?}");
        assert_eq!(tok.decode(&want, false).unwrap(), text);
        n += 1;
    }
    eprintln!("{n} texts match mistral_common");
}

#[test]
fn fuzz_texts_encode_exactly() {
    let (Some(tok), Some(path)) = (tokenizer(), std::env::var_os("QUENCH6K_TEST_TEKKEN_FUZZ")) else { return };
    let all = pyjson::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut bad = 0;
    let items = all.as_array().unwrap();
    for t in items {
        let text = t.get("text").unwrap().as_str().unwrap();
        let want = ids_of(t.get("ids").unwrap());
        let got = tok.encode(text);
        if got != want {
            if bad < 10 {
                eprintln!("mismatch {text:?}\n  pieces {:?}\n  got  {got:?}\n  want {want:?}", tok.pieces(text));
            }
            bad += 1;
        }
    }
    eprintln!("fuzz: {} texts, {bad} mismatches", items.len());
    assert_eq!(bad, 0);
}

#[test]
fn special_spellings_stay_text() {
    let Some(tok) = tokenizer() else { return };
    for s in ["[INST]", "</s>", "<s>", "[THINK]", "[TOOL_CALLS]", "[IMG]", "<SPECIAL_42>"] {
        assert!(tok.encode(s).iter().all(|&id| !tok.is_special(id)), "{s}");
    }
    let ids = tok.encode_with_specials("<s>[INST]hi[/INST]");
    assert_eq!(ids[..2], [tok.bos(), tok.special("[INST]").unwrap()]);
    assert_eq!(*ids.last().unwrap(), tok.special("[/INST]").unwrap());
}

#[test]
fn streaming_decode_matches_full_decode() {
    let Some(tok) = tokenizer() else { return };
    let text = "Grüße 你好，世界 🦀👩‍💻🇩🇰 naïve — ٣٤٥ \u{0301}x\n".repeat(30);
    let ids = tok.encode(&text);
    let mut d = StreamDecoder::default();
    let mut out = String::new();
    for &id in &ids {
        let piece = d.push(tok, id).unwrap();
        assert!(!piece.contains('\u{FFFD}'), "partial character emitted");
        out += &piece;
    }
    out += &d.finish();
    assert_eq!(out, text);
    // Bytes that never complete a character come out as U+FFFD at the end.
    let mut d = StreamDecoder::default();
    let byte = |b: u8| b as u32 + tok.num_special();
    assert_eq!(d.push(tok, byte(0xE4)).unwrap(), "");
    assert_eq!(d.push(tok, byte(0xBD)).unwrap(), "");
    assert_eq!(d.push(tok, byte(b'A')).unwrap(), "\u{FFFD}A");
    assert_eq!(d.push(tok, byte(0xF0)).unwrap(), "");
    assert_eq!(d.finish(), "\u{FFFD}");
}

fn render(fmt: &ChatFormat, req: &Json) -> Result<Encoded> {
    let r = Request::from_openai(req, &mut sized_image)?;
    fmt.encode(&r)
}

#[test]
fn conversations_render_exactly() {
    let Some(tok) = tokenizer() else { return };
    let fmt = ChatFormat::new(tok).unwrap();
    let convs = fixtures().get("conversations").unwrap().as_array().unwrap();
    for c in convs {
        let name = c.get("name").unwrap().as_str().unwrap();
        let want = ids_of(c.get("ids").unwrap());
        let got = render(&fmt, c.get("request").unwrap()).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        if got.ids != want {
            let at = got.ids.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.ids.len().min(want.len()));
            panic!(
                "{name}: first difference at {at}\n  got  {:?}\n  want {:?}",
                tok.decode(&got.ids[at.saturating_sub(8)..(at + 8).min(got.ids.len())], true),
                tok.decode(&want[at.saturating_sub(8)..(at + 8).min(want.len())], true)
            );
        }
        // Image spans point at their tokens.
        for s in &got.images {
            assert_eq!(got.ids[s.start], fmt.ids.img, "{name}");
            let end = s.start + ((s.cols + 1) * s.rows) as usize - 1;
            assert_eq!(got.ids[end], fmt.ids.img_end, "{name}");
        }
    }
    eprintln!("{} conversations match mistral_common", convs.len());
}

#[test]
fn rejected_requests_fail() {
    let Some(tok) = tokenizer() else { return };
    let fmt = ChatFormat::new(tok).unwrap();
    for c in fixtures().get("rejected").unwrap().as_array().unwrap() {
        let name = c.get("name").unwrap().as_str().unwrap();
        let r = render(&fmt, c.get("request").unwrap());
        assert!(r.is_err(), "{name} renders, mistral_common says {}", c.get("error").unwrap().as_str().unwrap());
    }
}

/// Past assistant turns, as the model would generate them, parse back into their reasoning,
/// content and calls, at once and streamed.
#[test]
fn assistant_turns_parse_back() {
    let Some(tok) = tokenizer() else { return };
    let mut turns = 0;
    for c in fixtures().get("conversations").unwrap().as_array().unwrap() {
        let name = c.get("name").unwrap().as_str().unwrap();
        for o in c.get("outputs").unwrap().as_array().unwrap() {
            let ids = ids_of(o.get("ids").unwrap());
            let parsed = output::parse(tok, &ids, None, 7).unwrap();
            assert_eq!(parsed.reasoning.as_deref(), o.get("reasoning").unwrap().as_str(), "{name}");
            assert_eq!(parsed.reasoning_closed, o.get("reasoning_closed").unwrap().as_bool().unwrap(), "{name}");
            assert_eq!(parsed.content, o.get("content").unwrap().as_str().unwrap(), "{name}");
            assert!(parsed.finished, "{name}");
            let calls = o.get("tool_calls").unwrap().as_array().unwrap();
            assert_eq!(parsed.calls.len(), calls.len(), "{name}");
            for (got, want) in parsed.calls.iter().zip(calls) {
                assert_eq!(got.name, want.get("name").unwrap().as_str().unwrap(), "{name}");
                assert_eq!(got.arguments, want.get("arguments").unwrap().as_str().unwrap(), "{name}");
                assert!(got.id.len() == 9 && got.id.bytes().all(|b| b.is_ascii_alphanumeric()), "{name}");
            }
            // Only non-object arguments are problems here.
            let bad_args = calls.iter().filter(|c| !c.get("arguments").unwrap().as_str().unwrap().starts_with('{')).count();
            assert_eq!(parsed.problems.len(), bad_args, "{name}: {:?}", parsed.problems);
            // Streamed events add up to the same reply.
            let mut p = OutputParser::new(tok, None, 7).unwrap();
            let (mut reasoning, mut content) = (String::new(), String::new());
            let mut args = vec![String::new(); calls.len()];
            for &id in &ids {
                for e in p.push(id).unwrap() {
                    match e {
                        Event::Reasoning(s) => reasoning += &s,
                        Event::Content(s) => content += &s,
                        Event::CallStart { index, id, name: n } => {
                            assert_eq!((id.as_str(), n.as_str()), (parsed.calls[index].id.as_str(), parsed.calls[index].name.as_str()))
                        }
                        Event::CallArgs { index, delta } => args[index] += &delta,
                    }
                }
            }
            let fin = p.finish();
            assert_eq!(fin, parsed, "{name}");
            assert_eq!(reasoning, parsed.reasoning.clone().unwrap_or_default(), "{name}");
            assert_eq!(content, parsed.content, "{name}");
            for (a, c) in args.iter().zip(&parsed.calls) {
                assert_eq!(a, &c.arguments, "{name}");
            }
            turns += 1;
        }
    }
    eprintln!("{turns} assistant turns parse back");
}

/// Calls parsed from output get ids; sent back with their results in any order, the results land
/// after the calls in the calls' order.
#[test]
fn call_ids_pair_results_in_the_next_request() {
    let Some(tok) = tokenizer() else { return };
    let fmt = ChatFormat::new(tok).unwrap();
    let conv = fixtures()
        .get("conversations")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c.get("name").unwrap().as_str() == Some("results-out-of-order"))
        .unwrap();
    let out_ids = ids_of(conv.get("outputs").unwrap().as_array().unwrap()[0].get("ids").unwrap());
    let parsed = output::parse(tok, &out_ids, Some(vec!["get_weather".into()]), 42).unwrap();
    assert!(parsed.problems.is_empty(), "{:?}", parsed.problems);
    let ids: Vec<&str> = parsed.calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids.len(), 3);
    assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
    let calls = parsed.openai_tool_calls();
    let request = |order: [usize; 3]| {
        let mut msgs = serde_json::json!([{"role": "user", "content": "Three cities"},
                                          {"role": "assistant", "content": null, "tool_calls": calls}]);
        for k in order {
            msgs.as_array_mut().unwrap().push(serde_json::json!(
                {"role": "tool", "tool_call_id": ids[k], "content": format!("result {}", ["A", "B", "C"][k])}));
        }
        // serde_json sorts object keys: that changes only the tools block, before the part compared.
        let body = serde_json::json!({"messages": msgs, "tools": [{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
        pyjson::parse(&body.to_string()).unwrap()
    };
    let in_order = render(&fmt, &request([0, 1, 2])).unwrap();
    for order in [[2, 0, 1], [1, 2, 0], [2, 1, 0]] {
        assert_eq!(render(&fmt, &request(order)).unwrap(), in_order, "{order:?}");
    }
    // The tail of the prompt (calls and results) is the fixture's, which mistral_common rendered from
    // results sent in the order C, A, B.
    let want = ids_of(conv.get("ids").unwrap());
    let tail = |v: &[u32]| v[v.iter().position(|&i| i == fmt.ids.end_inst).unwrap()..].to_vec();
    assert_eq!(tail(&in_order.ids), tail(&want));
}

#[test]
fn output_problems() {
    let Some(tok) = tokenizer() else { return };
    let ids = Ids::of(tok).unwrap();
    let t = |s: &str| tok.encode(s);
    let cat = |parts: &[&[u32]]| parts.concat();
    let tools = Some(vec!["get_weather".to_string()]);
    // Cut off before [ARGS].
    let p = output::parse(tok, &cat(&[&[ids.think], &t("x"), &[ids.end_think, ids.calls], &t("get_wea")]), tools.clone(), 1).unwrap();
    assert!(!p.finished && p.call_problem().unwrap().contains("cut off"), "{:?}", p.problems);
    // Arguments cut off mid-JSON.
    let p = output::parse(tok, &cat(&[&[ids.calls], &t("get_weather"), &[ids.args], &t("{\"city\": \"Os")]), tools.clone(), 1).unwrap();
    assert!(p.call_problem().unwrap().contains("not JSON"), "{:?}", p.problems);
    // Unknown tool.
    let p = output::parse(tok, &cat(&[&[ids.calls], &t("rm_rf"), &[ids.args], &t("{}"), &[ids.eos]]), tools.clone(), 1).unwrap();
    assert!(p.call_problem().unwrap().contains("unknown tool"), "{:?}", p.problems);
    // A good call; text after </s> is ignored.
    let p = output::parse(tok, &cat(&[&[ids.calls], &t("get_weather"), &[ids.args], &t("{\"city\": \"Oslo\"}"), &[ids.eos], &t("junk")]), tools, 1).unwrap();
    assert!(p.problems.is_empty() && p.finished && p.content.is_empty(), "{p:?}");
    assert_eq!(p.calls[0].arguments, "{\"city\": \"Oslo\"}");
    // No reasoning block: all content; a stray control token is reported, not shown.
    let p = output::parse(tok, &cat(&[&t("Hello "), &[ids.inst], &t("there"), &[ids.eos]]), None, 1).unwrap();
    assert_eq!((p.reasoning.as_deref(), p.content.as_str()), (None, "Hello there"));
    assert_eq!(p.problems, vec!["unexpected control token [INST]".to_string()]);
    assert!(p.call_problem().is_none());
}

// ---------------------------------------------------------------------------------------------
// The stage-0 oracle fixtures and the fork's outputs (outside the repository).

/// Width and height of a PNG file.
fn png_size(path: &Path) -> Result<ImageSize> {
    let b = std::fs::read(path)?;
    ensure!(b.len() > 24 && &b[1..4] == b"PNG", "{} is not a PNG", path.display());
    let be = |i: usize| u32::from_be_bytes(b[i..i + 4].try_into().unwrap());
    Ok(ImageSize { width: be(16), height: be(20) })
}

#[test]
fn stage0_fixture_prompts() {
    let (Some(tok), Some(dir)) = (tokenizer(), std::env::var_os("QUENCH6K_TEST_MISTRAL5_FIXTURES")) else { return };
    let dir = PathBuf::from(dir);
    let fmt = ChatFormat::new(tok).unwrap();
    let mut n = 0;
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("prompt.json").exists()).collect();
    names.sort();
    for d in names {
        let req = pyjson::parse(&std::fs::read_to_string(d.join("request.json")).unwrap()).unwrap();
        let prompt = pyjson::parse(&std::fs::read_to_string(d.join("prompt.json")).unwrap()).unwrap();
        let want = ids_of(prompt.get("prompt_ids").unwrap());
        let mut image = |p: &Json| png_size(&dir.join("images").join(p.get("file").and_then(Json::as_str).unwrap()));
        let t0 = std::time::Instant::now();
        let got = fmt.encode(&Request::from_openai(&req, &mut image).unwrap()).unwrap();
        assert!(got.ids == want, "{}", d.display());
        eprintln!("{:16} {:7} ids match ({:.1} ms)", d.file_name().unwrap().to_string_lossy(), want.len(), t0.elapsed().as_secs_f64() * 1e3);
        n += 1;
    }
    assert_eq!(n, 18);
}

#[test]
fn oracle_outputs_parse() {
    let (Some(tok), Some(dir)) = (tokenizer(), std::env::var_os("QUENCH6K_TEST_MISTRAL5_ORACLE")) else { return };
    let fork = PathBuf::from(dir).join("fork");
    let mut n = 0;
    let mut dirs: Vec<_> = std::fs::read_dir(&fork).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("chat.json").exists()).collect();
    dirs.sort();
    for d in dirs {
        let chat = pyjson::parse(&std::fs::read_to_string(d.join("chat.json")).unwrap()).unwrap();
        let ids = ids_of(chat.get("completion_ids").unwrap());
        let text = tok.decode(&ids, true).unwrap();
        let p = output::parse(tok, &ids, Some(vec!["get_weather".into()]), 0).unwrap();
        // The parts are the decoded text between the markers.
        let after_think = text.strip_prefix("[THINK]").expect("reasoning first");
        let (reasoning, rest) = after_think.split_once("[/THINK]").unwrap_or((after_think, ""));
        assert_eq!(p.reasoning.as_deref(), Some(reasoning), "{}", d.display());
        let content = rest.split("[TOOL_CALLS]").next().unwrap().trim_end_matches("</s>");
        assert_eq!(p.content, content, "{}", d.display());
        assert_eq!(p.calls.len(), rest.matches("[TOOL_CALLS]").count());
        let stop = chat.get("finish_reason").and_then(Json::as_str) == Some("stop");
        assert_eq!(p.finished, stop, "{}", d.display());
        if stop {
            assert!(p.problems.is_empty(), "{}: {:?}", d.display(), p.problems);
        }
        eprintln!("{:16} {:5} ids: reasoning {} chars, content {} chars, {} calls, problems {:?}",
            d.file_name().unwrap().to_string_lossy(), ids.len(), reasoning.len(), p.content.len(), p.calls.len(), p.problems);
        n += 1;
    }
    assert_eq!(n, 18);
}

/// Encoding speed on a large synthetic text (`cargo test --release -- --ignored --nocapture
/// tekken_throughput`). QUENCH6K_TEST_TEKKEN_BENCH: a JSON {"text", "ids"} to time and check instead.
#[test]
#[ignore]
fn tekken_throughput() {
    let Some(tok) = tokenizer() else { return };
    let (text, want) = match std::env::var_os("QUENCH6K_TEST_TEKKEN_BENCH") {
        Some(p) => {
            let v = pyjson::parse(&std::fs::read_to_string(p).unwrap()).unwrap();
            (v.get("text").unwrap().as_str().unwrap().to_string(), Some(ids_of(v.get("ids").unwrap())))
        }
        None => {
            let mut s = String::new();
            for t in fixtures().get("texts").unwrap().as_array().unwrap() {
                s += t.get("text").unwrap().as_str().unwrap();
                s += "\n";
            }
            (s.repeat((4 << 20) / s.len().max(1) + 1), None)
        }
    };
    let mut ends = Vec::new();
    let t0 = std::time::Instant::now();
    tok.piece_ends(&text, &mut ends);
    let pre = t0.elapsed().as_secs_f64();
    let mut best = f64::MAX;
    let mut ids = Vec::new();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        ids = tok.encode(&text);
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let t0 = std::time::Instant::now();
    let serial = tok.encode_threads(&text, 1);
    let one = t0.elapsed().as_secs_f64();
    assert_eq!(serial, ids);
    let t0 = std::time::Instant::now();
    let back = tok.decode(&ids, false).unwrap();
    let dec = t0.elapsed().as_secs_f64();
    assert_eq!(back, text);
    if let Some(w) = want {
        assert!(ids == w, "ids differ from mistral_common");
    }
    eprintln!(
        "{:.1} MB, {} pieces, {} tokens: pre-tokenizer {:.0} ms; encode {:.0} ms ({:.2} M tokens/s, {:.0} MB/s), one thread {:.0} ms ({:.2} M tokens/s); decode {:.0} ms",
        text.len() as f64 / 1e6,
        ends.len(),
        ids.len(),
        pre * 1e3,
        best * 1e3,
        ids.len() as f64 / best / 1e6,
        text.len() as f64 / best / 1e6,
        one * 1e3,
        ids.len() as f64 / one / 1e6,
        dec * 1e3
    );
}
