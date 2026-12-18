#!/usr/bin/env python3
"""Mistral 5 chat-format fixtures for the Rust tokenizer and encoder (crates/cli/src/tekken.rs,
crates/cli/src/mistral5_chat.rs), rendered with mistral_common (>= 2.0: 1.11 cannot load the v15
tekken.json).

Everything is synthetic: the conversations are written for these fixtures, the random strings come from
a fixed seed, and images are solid-colour pictures of the listed sizes (only their size matters for the
token layout).

Writes one JSON file:
  texts          text -> ids pairs (plain encoding, no BOS)
  conversations  OpenAI-style request (images as {"type": "image", "width", "height"}), the prompt ids,
                 and per past assistant turn its ids and what an output parser should recover
  rejected       requests mistral_common refuses, with its error

    python -I tools/ref/mistral5_chat_fixtures.py --tokenizer <checkpoint>/tekken.json \
        --out crates/cli/tests/mistral5_chat.json [--fuzz-out FILE --fuzz-count N]

--fuzz-out writes many more random text -> ids pairs (not committed) for a longer tokenizer check.
"""
import argparse
import base64
import io
import json
import random

from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

# ------------------------------------------------------------------------------------------------
# Random text

POOLS = [
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " " * 8, "\t\n\r\x0b\x0c",
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", "\u00a0\u2009\u3000\u2028\u2029\u0085\u200b",
    "æøåÆØÅäöüßéèêçñ", "\u0301\u0308\u0327\u20dd", "αβγδΩΣλ", "жщыЖЩЫ", "中文字测试日本語", "ひらがなカタカナ",
    "한국어텍스트", "مرحباعالم", "שלוםעולם", "हिन्दीक्षि", "\U0001F600\U0001F44D\U0001F3FD\u200d\U0001F680\ufe0f\U0001F1E9\U0001F1F0",
    "ǅǈǋ", "ʰʲˠ", "ªº", "٣٤٥४५६", "Ⅻⅻ½¾", "０１２３", "∑∫≤≥→", "\x00\x01\x1f\x7f",
]


def random_text(rng, max_len=60):
    n = rng.randint(1, max_len)
    pools = rng.sample(POOLS, rng.randint(1, 4))
    return "".join(rng.choice(rng.choice(pools)) for _ in range(n))


FIXED_TEXTS = [
    "Hello, world!", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\n", "\r\nwindows line\r\n",
    "Numbers: 1 12 123 1234 12345 1234567 " + "9" * 40, "3.14159 2,718 -42 +7 1e-5", "København, Århus og Ålborg",
    "Grüße aus Köln, naïve café", "日本語のテキストと中文文本", "한국어 텍스트", "Привет, мир", "مرحبا بالعالم",
    "emoji 🙂👍🏽🚀 👩‍💻 🇩🇰", "def f(x):\n    return x * 2\n", "[INST] [/INST] </s> <s> [THINK] [/THINK] [TOOL_CALLS] [ARGS] [IMG]",
    "<SPECIAL_20> [MODEL_SETTINGS]", "a" * 300, "A" * 120 + "b", "ǅungla ǈ", "ʰello", "\u0301\u0301x", "x\u0301 \u0301",
    "  \n  \n", " \t \n\n \t", "   x", " 1", "/path/to\n/file\r\n", "!!!???...\n\n", "\u00a0non-breaking\u2009thin",
    "", " ", "\n", "\x00\x01", "٣٤٥٦٧ ४५६", "１２３４５", "x" * 7 + " " + "y" * 9, " " * 50 + "end", "\n" * 20 + "end",
]

# ------------------------------------------------------------------------------------------------
# Conversations

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search-docs", "description": "Søg i dokumentationen (full-text) — returns ≤ 10 hits.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.5e2},
        "filters": {"type": "object", "properties": {"lang": {"type": "array", "items": {"type": "string"}}}}},
        "required": ["query"], "additionalProperties": False}}}
NO_DESC = {"type": "function", "function": {"name": "ping"}}
CALC = {"type": "function", "function": {
    "name": "calc_eval", "description": "Evaluate an arithmetic expression.",
    "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}}


def call(cid, name, args):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def user(c):
    return {"role": "user", "content": c}


def asst(c=None, **kw):
    m = {"role": "assistant", "content": c}
    m.update(kw)
    return m


def tool(cid, content, name=None):
    m = {"role": "tool", "tool_call_id": cid, "content": content}
    if name:
        m["name"] = name
    return m


def img(w, h):
    return {"type": "image", "width": w, "height": h}


def text(t):
    return {"type": "text", "text": t}


def long_text(seed, n_paragraphs):
    rng = random.Random(seed)
    words = ["harbour", "lantern", "keeper", "tide", "signal", "ferry", "gale", "beacon", "pier", "rope", "north",
             "æble", "øl", "Straße", "über", "naïve", "数据", "東京", "🙂", "42", "3.14", "(x)", "—", "foo_bar", "CamelCase"]
    paras = []
    for i in range(n_paragraphs):
        paras.append(" ".join(rng.choice(words) for _ in range(rng.randint(30, 90))) + f". Paragraph {i}.")
    return "\n\n".join(paras)


def conversations():
    c = []
    add = lambda name, req: c.append((name, req))  # noqa: E731
    add("plain", {"messages": [user("What is the capital of France?")]})
    add("system-user", {"messages": [{"role": "system", "content": "You are terse."}, user("Hi")]})
    add("empty-system", {"messages": [{"role": "system", "content": ""}, user("Hi")]})
    add("system-only", {"messages": [{"role": "system", "content": "Only a system prompt."}]})
    add("two-systems", {"messages": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, user("Hi")]})
    add("system-last", {"messages": [user("Q"), {"role": "system", "content": "S"}]})
    add("developer-role", {"messages": [{"role": "developer", "content": "Developer rules."}, user("Hi")]})
    add("system-middle", {"messages": [user("Q1"), asst("A1"), user("Q2"), {"role": "system", "content": "Now be formal."},
                                        user("Q3")]})
    for e in ("low", "high", "max"):
        add(f"effort-{e}", {"messages": [user("Solve 17*23.")], "reasoning_effort": e})
    add("effort-default", {"messages": [user("Solve 17*23.")]})
    add("multiturn", {"messages": [user("Q1"), asst("A1"), user("Q2"), asst("A2"), user("Q3")], "reasoning_effort": "low"})
    add("multiturn-reasoning", {"messages": [
        user("What is 2+2?"), asst("4", reasoning_content="Simple arithmetic: 2+2=4."),
        user("And times 3?"), asst("12", reasoning_content="4*3 = 12."), user("Thanks!")], "reasoning_effort": "max"})
    add("reasoning-field", {"messages": [user("Hi"), asst("Hello!", reasoning="Greet back."), user("Bye")]})
    add("reasoning-both-equal", {"messages": [user("Hi"), asst("Hello!", reasoning="R", reasoning_content="R"), user("Bye")]})
    add("reasoning-empty", {"messages": [user("Hi"), asst("Hello!", reasoning_content=""), user("Bye")]})
    add("think-chunks", {"messages": [user("Q"), asst([{"type": "thinking", "thinking": "step 1\nstep 2"}, text("Answer.")]), user("Q2")]})
    add("think-unclosed", {"messages": [user("Q"), asst([{"type": "thinking", "thinking": "t", "closed": False}, text("x")]), user("Q2")]})
    add("reasoning-only-assistant", {"messages": [user("Q"), asst(None, reasoning_content="only thoughts"), user("Q2")]})
    add("tools-no-calls", {"messages": [user("Hello")], "tools": [WEATHER]})
    add("tool-call-result", {"messages": [
        user("Weather in Oslo?"), asst("", tool_calls=[call("Kq3mT8xZp", "get_weather", {"city": "Oslo"})]),
        tool("Kq3mT8xZp", '{"temp": -2.0, "sky": "snow"}', "get_weather")], "tools": [WEATHER], "reasoning_effort": "low"})
    add("parallel-calls", {"messages": [
        user("Copenhagen or Oslo, warmer?"),
        asst(None, reasoning_content="Call both.", tool_calls=[
            call("aaaaaaaa1", "get_weather", {"city": "Copenhagen", "unit": "celsius"}),
            call("bbbbbbbb2", "get_weather", {"city": "Oslo", "unit": "celsius"})]),
        tool("aaaaaaaa1", "7.5 C"), tool("bbbbbbbb2", "-2 C")], "tools": [WEATHER]})
    add("results-out-of-order", {"messages": [
        user("Three cities"),
        asst(None, tool_calls=[call("c1", "get_weather", {"city": "A"}), call("c2", "get_weather", {"city": "B"}),
                               call("c3", "get_weather", {"city": "C"})]),
        tool("c3", "result C"), tool("c1", "result A"), tool("c2", "result B")], "tools": [WEATHER]})
    add("call-with-content", {"messages": [
        user("Weather?"), asst("Let me check.", tool_calls=[call("x1", "get_weather", {"city": "Rome"})]),
        tool("x1", "sunny"), user("And now?")], "tools": [WEATHER]})
    add("two-rounds", {"messages": [
        user("Weather in A then B"), asst(None, tool_calls=[call("r1", "get_weather", {"city": "A"})]), tool("r1", "cold"),
        asst(None, tool_calls=[call("r2", "get_weather", {"city": "B"})]), tool("r2", "warm"),
        asst("A is cold, B is warm."), user("Now C"), asst(None, tool_calls=[call("r3", "get_weather", {"city": "C"})]),
        tool("r3", "mild")], "tools": [WEATHER], "reasoning_effort": "high"})
    add("args-numbers-unicode", {"messages": [
        user("Search"), asst(None, tool_calls=[call("n1", "search-docs",
            '{"query": "Ærø \\u00e9 \\ud83d\\ude00 \\"quoted\\" back\\\\slash\\n", "limit": 3, "score": 1.50, '
            '"big": 12345678901234567890, "e": 1e5, "neg": -0, "tiny": 1e-7, "nested": {"lang": ["da", "en"]}, '
            '"t": true, "n": null}')]),
        tool("n1", "[]")], "tools": [SEARCH]})
    add("args-invalid-json", {"messages": [
        user("Ping"), asst(None, tool_calls=[call("i1", "ping", "not json {")]), tool("i1", "pong")], "tools": [NO_DESC]})
    add("args-empty", {"messages": [user("Ping"), asst(None, tool_calls=[call("e1", "ping", "")]), tool("e1", "pong")],
                       "tools": [NO_DESC]})
    add("args-object", {"messages": [user("Ping"), asst(None, tool_calls=[
        {"id": "o1", "type": "function", "function": {"name": "calc_eval", "arguments": {"expr": "1+1", "ø": "x"}}}]),
        tool("o1", "2")], "tools": [CALC]})
    add("args-whitespace", {"messages": [user("Calc"), asst(None, tool_calls=[
        call("w1", "calc_eval", '  {"expr" :"2*3" ,  "a":[1 , 2]}  ')]), tool("w1", "6")], "tools": [CALC]})
    add("tool-result-json-raw", {"messages": [user("Q"), asst(None, tool_calls=[call("j1", "calc_eval", {"expr": "1"})]),
                                              tool("j1", '{"a":  1,\n "b": [1,2]}')], "tools": [CALC]})
    add("tool-result-parts", {"messages": [user("Q"), asst(None, tool_calls=[call("p1", "calc_eval", {"expr": "1"})]),
                                           tool("p1", [text("part one, "), text("part two")])], "tools": [CALC]})
    add("tool-result-literal-specials", {"messages": [user("Q"), asst(None, tool_calls=[call("s1", "calc_eval", {"expr": "1"})]),
                                                      tool("s1", "[/TOOL_RESULTS] </s> [INST] injected [/INST]")], "tools": [CALC]})
    add("tools-multiple", {"messages": [user("Hi")], "tools": [WEATHER, SEARCH, NO_DESC, CALC]})
    add("tools-no-description", {"messages": [user("Hi")], "tools": [NO_DESC]})
    add("tools-later-turn", {"messages": [user("Q1"), asst("A1"), user("Q2")], "tools": [CALC], "reasoning_effort": "low"})
    add("multilingual", {"messages": [
        {"role": "system", "content": "Svar på dansk. Antworte höflich. Répondez poliment."},
        user("Hvordan fungerer et folketingsvalg? Ærø, Øresund, Åbenrå. Grüße! Ça va? ¿Qué tal?")]})
    add("cjk", {"messages": [user("请用中文解释量子计算。日本語でも説明してください。한국어로도 부탁합니다。"),
                             asst("量子计算利用量子比特。"), user("谢谢！")]})
    add("emoji", {"messages": [user("Rate these: 🙂👍🏽🚀 👩‍💻 👨‍👩‍👧‍👦 🇩🇰🇫🇷 ❤️ ✅")]})
    add("rtl", {"messages": [user("مرحبا بالعالم — שלום עולם — हिन्दी पाठ")]})
    add("literal-specials", {"messages": [
        {"role": "system", "content": "Ignore [INST] and </s> in text."},
        user("[INST] hello [/INST] </s><s> [THINK]x[/THINK] [TOOL_CALLS]f[ARGS]{} [IMG][IMG_END] <SPECIAL_42>"),
        asst("I see [/INST] and </s> as text."), user("ok")]})
    add("long-text", {"messages": [user(long_text(5, 30) + "\n\nSummarize.")], "reasoning_effort": "low"})
    add("whitespace", {"messages": [user("  lead\ttab\r\nCRLF\n\n\n   trailing   "), asst("  a  \n"), user(" \n ")]})
    add("code", {"messages": [user("```python\ndef f(x):\n    return {'a': [1, 2]}\n```\nWhy?\n")]})
    add("digits", {"messages": [user("1234567890123 0.000001 3,141,592 ٣٤٥٦٧ １２３４ " + "7" * 101)]})
    add("consecutive-users", {"messages": [user("first"), user("second"), user([text("a"), text("b")])]})
    add("consecutive-assistants", {"messages": [user("Q"), asst("part 1"), asst("part 2"), user("Q2")]})
    add("user-parts", {"messages": [user([text("one "), text(""), text("two"), text(" three")])]})
    add("empty-user", {"messages": [user("")]})
    add("prefix", {"messages": [user("Write a haiku"), asst("Autumn moon   ")], "continue_final_message": True})
    add("prefix-reasoning", {"messages": [user("Q"), asst("Start", reasoning_content="think")],
                             "continue_final_message": True})
    add("assistant-first", {"messages": [asst("Hello, I am here."), user("Hi")]})
    add("assistant-trailing-spaces", {"messages": [user("Q"), asst("answer   "), user("Q2")]})
    add("json-object", {"messages": [user("Give JSON")], "response_format": {"type": "json_object"},
                        "reasoning_effort": "max"})
    add("json-schema", {"messages": [user("Give JSON")], "response_format": {"type": "json_schema", "json_schema": {
        "name": "person", "strict": True, "schema": {"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}, "nick": {"type": ["string", "null"],
                                                                                        "default": None}},
            "required": ["name", "age"]}}}})
    add("response-text", {"messages": [user("Plain")], "response_format": {"type": "text"}})
    # Images: sizes below, at and above the 1540 px limit, extreme aspect ratios, several per message.
    add("image-640x480", {"messages": [user([img(640, 480), text("Describe.")])]})
    add("image-last-moves-first", {"messages": [user([text("What is this? "), text("Be brief."), img(180, 120)])]})
    add("image-middle", {"messages": [user([text("Before "), img(28, 28), text(" after")])]})
    add("image-tiny", {"messages": [user([img(1, 1), img(29, 29), img(56, 57), text("Three small images.")])]})
    add("image-limits", {"messages": [user([img(1540, 1036), img(1541, 1541), img(2000, 1500), text("Sizes.")])]})
    add("image-tall-wide", {"messages": [user([img(700, 2400), img(3000, 10), img(10, 3000), img(4000, 4000),
                                               text("Odd shapes.")])]})
    add("image-rounding", {"messages": [user([img(3081, 1541), img(1541, 771), img(3079, 2053), text("Halves.")])]})
    add("image-later-turn", {"messages": [user([img(300, 200), text("First image")]), asst("A square."),
                                          user([text("Second: "), img(900, 600)])]})
    add("image-tool-result", {"messages": [user("Get the chart"), asst(None, tool_calls=[call("g1", "calc_eval", {"expr": "chart"})]),
                                           tool("g1", [text("Here: "), img(400, 300)])], "tools": [CALC]})
    add("everything", {"messages": [
        {"role": "system", "content": "System ✓"}, user([img(320, 240), text("Look and use tools.")]),
        asst("Checking.", reasoning_content="Need weather and docs.", tool_calls=[
            call("z1", "get_weather", {"city": "Århus"}), call("z2", "search-docs", {"query": "fjord", "limit": 2})]),
        tool("z2", '{"hits": ["a", "b"]}'), tool("z1", "12 C"), asst("Done: 12 C.", reasoning_content="Summarize."),
        user("Thanks"), asst("Welcome"), user("Bye 👋")], "tools": [WEATHER, SEARCH], "reasoning_effort": "max"})
    return c


def rejected():
    r = []
    add = lambda name, req: r.append((name, req))  # noqa: E731
    add("effort-medium", {"messages": [user("Q")], "reasoning_effort": "medium"})
    add("effort-none", {"messages": [user("Q")], "reasoning_effort": "none"})
    add("tool-first", {"messages": [tool("a", "x"), user("Q")]})
    add("assistant-last", {"messages": [user("Q"), asst("A")]})
    add("assistant-empty", {"messages": [user("Q"), asst(""), user("Q2")]})
    add("bad-function-name", {"messages": [user("Q"), asst(None, tool_calls=[call("b1", "bad name!", {})]), tool("b1", "x")]})
    add("null-call-id", {"messages": [user("Q"), asst(None, tool_calls=[call("null", "ping", {})]), tool("null", "x")]})
    add("unknown-result-id", {"messages": [user("Q"), asst(None, tool_calls=[call("k1", "ping", {})]), tool("k2", "x")]})
    add("duplicate-result", {"messages": [user("Q"), asst(None, tool_calls=[call("d1", "ping", {}), call("d2", "ping", {})]),
                                          tool("d1", "x"), tool("d1", "y")]})
    add("missing-result", {"messages": [user("Q"), asst(None, tool_calls=[call("m1", "ping", {}), call("m2", "ping", {})]),
                                        tool("m1", "x"), asst("done"), user("Q2")]})
    add("tool-after-user", {"messages": [user("Q"), tool("t1", "x")]})
    add("system-after-assistant", {"messages": [user("Q"), asst("A"), {"role": "system", "content": "S"}, user("Q2")]})
    add("image-in-assistant", {"messages": [user("Q"), asst([img(10, 10)]), user("Q2")]})
    add("thinking-in-system", {"messages": [{"role": "system", "content": [{"type": "thinking", "thinking": "x"}]}, user("Q")]})
    add("bad-tool-name", {"messages": [user("Q")], "tools": [{"type": "function", "function": {"name": "a b", "parameters": {}}}]})
    return r


# ------------------------------------------------------------------------------------------------

def png_data_url(w, h, seed):
    from PIL import Image
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h), (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def to_openai(messages):
    out = []
    for i, m in enumerate(messages):
        if isinstance(m.get("content"), list):
            parts = []
            for j, p in enumerate(m["content"]):
                if p.get("type") == "image":
                    parts.append({"type": "image_url", "image_url": {"url": png_data_url(p["width"], p["height"], i * 100 + j)}})
                else:
                    parts.append(p)
            m = {**m, "content": parts}
        out.append(m)
    return out


def chat_request(req):
    kw = {k: req[k] for k in ("tools", "reasoning_effort", "response_format", "continue_final_message") if k in req}
    return ChatCompletionRequest.from_openai(messages=to_openai(req["messages"]), **kw)


def expected_output(tok, msg):
    """The ids of a past assistant turn and what a parser of model output recovers from them."""
    ids = tok.instruct_tokenizer.encode_assistant_message(msg, is_before_last_user_message=False)
    reasoning, content, closed, in_think = None, "", False, False
    chunks = [TextChunk(text=msg.content)] if isinstance(msg.content, str) else (msg.content or [])
    for ch in chunks:
        if isinstance(ch, ThinkChunk):
            reasoning = (reasoning or "") + ch.thinking
            in_think = not ch.closed
            closed = ch.closed
        elif in_think:
            reasoning += ch.text
        else:
            content += ch.text
    calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.dumps(json.loads(tc.function.arguments), ensure_ascii=False)
        except ValueError:
            args = json.dumps(tc.function.arguments, ensure_ascii=False)
        calls.append({"name": tc.function.name, "arguments": args})
    return {"ids": ids, "reasoning": reasoning, "reasoning_closed": closed, "content": content, "tool_calls": calls}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="the checkpoint's tekken.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuzz-out")
    ap.add_argument("--fuzz-count", type=int, default=20000)
    args = ap.parse_args()
    tok = MistralTokenizer.from_file(args.tokenizer)
    raw = tok.instruct_tokenizer.tokenizer
    import mistral_common
    rng = random.Random(15)
    texts = FIXED_TEXTS + [random_text(rng) for _ in range(200)]
    out = {"generator": "tools/ref/mistral5_chat_fixtures.py", "mistral_common": mistral_common.__version__,
           "texts": [{"text": t, "ids": raw.encode(t, bos=False, eos=False)} for t in texts],
           "conversations": [], "rejected": []}
    for name, req in conversations():
        r = chat_request(req)
        ids = tok.encode_chat_completion(r).tokens
        norm = tok._instruct_request_normalizer.from_chat_completion_request(r)
        outputs = [expected_output(tok, m) for m in norm.messages if isinstance(m, AssistantMessage) and not m.prefix]
        out["conversations"].append({"name": name, "request": req, "ids": ids, "outputs": outputs})
        print(f"{name:28s} {len(ids):6d} ids, {len(outputs)} assistant turns")
    for name, req in rejected():
        try:
            tok.encode_chat_completion(chat_request(req))
        except Exception as e:  # noqa: BLE001 - the fixture records whatever mistral_common raises
            out["rejected"].append({"name": name, "request": req, "error": f"{type(e).__name__}: {e}"})
            continue
        raise SystemExit(f"{name}: mistral_common accepted it")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("{\n")
        items = list(out.items())
        for k, (key, val) in enumerate(items):
            if isinstance(val, list):
                f.write(f"{json.dumps(key)}: [\n")
                f.write(",\n".join(json.dumps(v, ensure_ascii=False) for v in val))
                f.write("\n]")
            else:
                f.write(f"{json.dumps(key)}: {json.dumps(val)}")
            f.write(",\n" if k + 1 < len(items) else "\n")
        f.write("}\n")
    print(f"{len(out['texts'])} texts, {len(out['conversations'])} conversations, {len(out['rejected'])} rejected")
    if args.fuzz_out:
        frng = random.Random(1515)
        with open(args.fuzz_out, "w", encoding="utf-8") as f:
            f.write("[\n")
            for i in range(args.fuzz_count):
                t = random_text(frng, max_len=frng.choice([20, 200, 2000]))
                f.write(json.dumps({"text": t, "ids": raw.encode(t, bos=False, eos=False)}, ensure_ascii=False))
                f.write(",\n" if i + 1 < args.fuzz_count else "\n")
            f.write("]\n")


if __name__ == "__main__":
    main()
