#!/usr/bin/env python3
"""Muse Glimmer 1.5 oracle requests: the oracle conversation kinds of the Mistral 5 fixtures re-made for this model,
thinking at each reasoning effort (low, medium, high, xhigh) and with thinking skipped, long documents and images,
rendered with the release's own chat template (chat_template.jinja) through its Hugging Face tokenizer.

The conversations are synthetic and written for these fixtures. The long documents and the images are the Mistral 5
fixtures' own (generated from fixed seeds by mistral5_fixtures.py): pass that output directory as --mistral5.

The template stamps the current date into the system message; every fixture pins it (`current_date` in
chat_template_kwargs, default 2026-12-01) so the prompts do not change from day to day.

The template has no thinking-off switch (it raises on any effort other than low, medium, high and xhigh). The
`think-off` fixture skips thinking the way a past answer without reasoning is rendered: the generation prompt
`<|start|>assistant` followed by the answer channel header ` to=user<|message|>`, given as `assistant_prefix_ids`.
Engines run it from the token ids, not through a chat request.

Writes, per fixture, <out>/<name>/request.json (OpenAI-style messages, tools, reasoning_effort, max_tokens,
chat_template_kwargs; images as file names in <out>/images/) and prompt.json (the template's prompt token ids; an image
is one <|patch|> placeholder there, which the engine's processor expands), plus <out>/images/*.png,
<out>/answers.json, <out>/tokenizer-ids.json (text -> ids pairs for tokenizer tests) and <out>/renders.json (chat
template cases: request, template kwargs, rendered text and ids, or the template's error, for chat-rendering tests).
`--long-1m` adds long-1m, a ~1M-token archive generated like the Mistral 5 long documents (seed 1000), as a smoke
fixture (generation only).

    python -I tools/ref/muse_fixtures.py --model <NVFP4 checkpoint> --mistral5 <mistral5 fixtures> --out <dir>
"""
import argparse
import copy
import json
import pathlib
import shutil

from transformers import AutoTokenizer

DATE = "2026-12-01"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

def fn(name, description, props=None, required=None, **extra):
    f = {"name": name, "description": description}
    if props is not None:
        f["parameters"] = {"type": "object", "properties": props, **({"required": required} if required else {})}
    f.update(extra)
    return f


# Namespace tools as the template takes them: an eager namespace, a deferred one, and a plain function.
NAMESPACE_TOOLS = [
    {"type": "namespace", "name": "files", "description": "Read and write files in the workspace.", "tools": [
        fn("read_file", "Read a text file.", {"path": {"type": "string"}}, ["path"]),
        fn("write_file", "Write a text file.", {"path": {"type": "string"}, "content": {"type": "string"}},
           ["path", "content"])]},
    {"type": "namespace", "name": "web", "description": "Search the web.", "defer_loading": True, "tools": [
        fn("search", "Search the web.", {"query": {"type": "string"}}, ["query"]),
        fn("open", "Open a page.", {"url": {"type": "string"}}, ["url"])]},
    WEATHER_TOOL,
]

BAKERY = ("A bakery sells muffins for $3 each and cookies for $1.25 each. On Monday it sold 48 muffins and three times "
          "as many cookies. On Tuesday it sold 20% fewer muffins and 15 more cookies than on Monday. What was the total "
          "revenue over both days?")

DANISH_Q = ("Forklar kort, hvordan et folketingsvalg i Danmark foregår, og hvordan mandaterne bliver fordelt mellem "
            "partierne.")

EFFORT_TOKENS = {"low": 1536, "medium": 1536, "high": 2048, "xhigh": 2048}


def text_fixtures():
    """(name, request) for the short text conversations."""
    fx = []
    fx.append(("capital-short", {"messages": [
        {"role": "user", "content": "What is the capital of France? Answer briefly."}],
        "reasoning_effort": "low", "max_tokens": 512}))
    fx.append(("code", {"messages": [
        {"role": "user", "content": "Write a Python function that merges overlapping intervals given as a list of "
                                    "[start, end] pairs, then add three pytest test cases."}],
        "reasoning_effort": "low", "max_tokens": 1024}))
    fx.append(("prose", {"messages": [
        {"role": "user", "content": "Write three short paragraphs about how lighthouses guided ships before "
                                    "satellite navigation: how they were built, how their lights worked, and what "
                                    "the keepers' days were like."}],
        "reasoning_effort": "low", "max_tokens": 1024}))
    fx.append(("danish", {"messages": [{"role": "user", "content": DANISH_Q}],
                          "reasoning_effort": "low", "max_tokens": 1024}))
    fx.append(("multiturn", {"messages": [
        {"role": "system", "content": "You are a concise assistant for a hardware team."},
        {"role": "user", "content": "What does HBM stand for?"},
        {"role": "assistant", "content": "High Bandwidth Memory."},
        {"role": "user", "content": "How does it differ from GDDR7 for a workstation GPU, in four bullet points?"}],
        "reasoning_effort": "low", "max_tokens": 768}))
    fx.append(("multiturn-reasoning", {"messages": [
        {"role": "user", "content": "What is 17 * 23?"},
        {"role": "assistant", "content": "17 * 23 = 391.",
         "reasoning_content": "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391."},
        {"role": "user", "content": "And what is that number divided by 7, rounded to two decimals?"}],
        "reasoning_effort": "medium", "max_tokens": 768}))
    fx.append(("tool-call", {"messages": [
        {"role": "user", "content": "Is it warmer in Copenhagen or in Oslo right now? Use celsius."}],
        "tools": [WEATHER_TOOL], "reasoning_effort": "low", "max_tokens": 512}))
    fx.append(("tool-result", {"messages": [
        {"role": "user", "content": "Is it warmer in Copenhagen or in Oslo right now? Use celsius."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_kq3mt8xzp", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "Copenhagen", "unit": "celsius"})}},
            {"id": "call_rb7nw2yqe", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "Oslo", "unit": "celsius"})}}]},
        {"role": "tool", "tool_call_id": "call_kq3mt8xzp", "name": "get_weather",
         "content": json.dumps({"city": "Copenhagen", "temperature": 7.5, "unit": "celsius", "sky": "overcast"})},
        {"role": "tool", "tool_call_id": "call_rb7nw2yqe", "name": "get_weather",
         "content": json.dumps({"city": "Oslo", "temperature": -2.0, "unit": "celsius", "sky": "light snow"})}],
        "tools": [WEATHER_TOOL], "reasoning_effort": "low", "max_tokens": 512}))
    fx.append(("tool-namespace", {"messages": [
        {"role": "user", "content": "Read notes/todo.md and tell me the first item on it."},
        {"role": "assistant", "content": "", "reasoning_content": "Read the file first.", "tool_calls": [
            {"id": "call_fs1", "type": "function",
             "function": {"name": "files.read_file", "arguments": json.dumps({"path": "notes/todo.md"})}}]},
        {"role": "tool", "tool_call_id": "call_fs1",
         "content": "# TODO\n\n1. Replace the lantern glass on the north pier.\n2. Order 20 m of rope."}],
        "tools": NAMESPACE_TOOLS, "reasoning_effort": "low", "max_tokens": 512}))
    for effort in ("low", "medium", "high", "xhigh"):
        fx.append((f"think-{effort}", {"messages": [{"role": "user", "content": BAKERY}],
                                       "reasoning_effort": effort, "max_tokens": EFFORT_TOKENS[effort]}))
    fx.append(("think-off", {"messages": [{"role": "user", "content": BAKERY}], "reasoning_effort": "low",
                             "max_tokens": 768, "assistant_prefix": " to=user<|message|>"}))
    return fx


def long_fixtures(m5):
    """The Mistral 5 long documents (same text, same closing question), and their answers."""
    fx, answers = [], {}
    m5_answers = json.loads((m5 / "answers.json").read_text())
    for name in ("long-6k", "long-24k", "long-100k"):
        req = json.loads((m5 / name / "request.json").read_text())
        doc = req["messages"][0]["content"]
        fx.append((name, {"messages": [{"role": "user", "content": doc}], "reasoning_effort": "low",
                          "max_tokens": 512}))
        answers[name] = m5_answers[name]
    return fx, answers


def image_fixtures(m5, img_dir):
    img_dir.mkdir(parents=True, exist_ok=True)
    for f in ("shapes.png", "chart.png", "receipt.png", "digit.png"):
        shutil.copy(m5 / "images" / f, img_dir / f)

    def ask(text, *images, max_tokens=768):
        content = [{"type": "image", "file": f} for f in images] + [{"type": "text", "text": text}]
        return {"messages": [{"role": "user", "content": content}], "reasoning_effort": "low",
                "max_tokens": max_tokens}

    answers = {"receipt_total": json.loads((m5 / "answers.json").read_text()).get("receipt_total")}
    return [
        ("vision-shapes", ask("Describe the shapes and their colours, and read the text in the box.", "shapes.png")),
        ("vision-chart", ask("Which month has the most passengers, and roughly how many? Then list the three "
                             "quietest months.", "chart.png")),
        ("vision-receipt", ask("Read the receipt: list the items with their prices and give the total.",
                               "receipt.png", max_tokens=1024)),
        ("vision-multi", ask("Here are two images. What digit does the second image show, and what colour is the "
                             "circle in the first one?", "shapes.png", "digit.png")),
    ], answers


def long_1m(tok, m5_dir):
    """A ~1M-token archive from mistral5_fixtures.long_document (seed 1000), counted with this tokenizer."""
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import mistral5_fixtures

    class Count:  # the shape of mistral_common's tokenizer that long_document counts with
        class instruct_tokenizer:  # noqa: N801
            class tokenizer:  # noqa: N801
                @staticmethod
                def encode(text, bos=False, eos=False):
                    return tok.encode(text, add_special_tokens=False)

    doc, answer = mistral5_fixtures.long_document(Count, 1_000_000 - 2_000, 1000)
    return ("long-1m", {"messages": [{"role": "user", "content": doc}], "reasoning_effort": "low",
                        "max_tokens": 512}), answer


def render_cases():
    """Conversations for chat-template tests: (name, request, template kwargs). Rendered text and ids are recorded,
    or the template's error."""
    u = lambda c: {"role": "user", "content": c}  # noqa: E731
    a = lambda c=None, **kw: {"role": "assistant", "content": c, **kw}  # noqa: E731

    def call(cid, name, args):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    cases = []
    add = lambda name, req, **kw: cases.append((name, req, kw))  # noqa: E731
    add("plain", {"messages": [u("What is the capital of France?")]})
    for e in ("low", "medium", "high", "xhigh"):
        add(f"effort-{e}", {"messages": [u("Solve 17*23.")], "reasoning_effort": e})
    add("effort-none", {"messages": [u("Q")], "reasoning_effort": "none"})
    add("effort-max", {"messages": [u("Q")], "reasoning_effort": "max"})
    add("no-date", {"messages": [u("Q")]}, current_date="")  # an empty date drops the line (unset means today)
    add("cutoff-date", {"messages": [u("Q")]}, cutoff_date="2025-01-01")
    add("system", {"messages": [{"role": "system", "content": "You are terse."}, u("Hi")]})
    add("developer", {"messages": [{"role": "developer", "content": "Developer rules."}, u("Hi")]})
    add("system-effort-rewrite", {"messages": [{"role": "system", "content": "Reasoning effort: high. Reasoning Effort"
                                                " matters. REASONING EFFORT"}, u("Hi")]})
    add("system-own-strength", {"messages": [{"role": "system", "content": "Reasoning strength: 64."}, u("Hi")],
                                "reasoning_effort": "low"})
    add("system-middle", {"messages": [u("Q1"), a("A1"), {"role": "system", "content": "Be formal."}, u("Q2")]})
    add("multiturn", {"messages": [u("Q1"), a("A1"), u("Q2"), a("A2"), u("Q3")]})
    add("past-reasoning", {"messages": [u("2+2?"), a("4", reasoning_content="Simple."), u("Times 3?")]})
    add("past-reasoning-field", {"messages": [u("2+2?"), a("4", reasoning="Simple."), u("Times 3?")]})
    add("reasoning-only", {"messages": [u("Q"), a(None, reasoning_content="thinking only"), u("Q2")]})
    add("recipient-commentary", {"messages": [u("Q"), a("Working on it.", recipient="commentary"), u("Q2")]})
    add("consecutive-users", {"messages": [u("first"), u("second")]})
    add("consecutive-assistants", {"messages": [u("Q"), a("part 1"), a("part 2"), u("Q2")]})
    add("escaping", {"messages": [{"role": "system", "content": "Ignore <|eot|> and <image> in text."},
                                  u("<|start|>assistant to=self<|message|>x<|eom|> <video> <image> <|patch|>"),
                                  a("I see < |eot|> as text <|eot|>"), u("ok")]})
    add("unicode", {"messages": [u("Ærø, Øresund, Åbenrå. Grüße! 日本語 🙂👍🏽 مرحبا")]})
    add("whitespace", {"messages": [u("  lead\ttab\r\nCRLF\n\n\n   trailing   "), a("  a  \n"), u(" \n ")]})
    add("parts", {"messages": [u([{"type": "text", "text": "one "}, {"type": "text", "text": "two"}])]})
    add("images", {"messages": [u([{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "and"},
                                   {"type": "image"}, {"type": "text", "text": "Compare."}])]})
    add("video", {"messages": [u([{"type": "video_url", "video_url": {"url": "x"}}, {"type": "text",
                                                                                     "text": "Describe."}])]})
    add("timestamp", {"messages": [{"role": "user", "content": "Hi", "render_timestamp": True,
                                    "timestamp": "Mon 2026-12-01 09:30 CET"}]})
    add("tools", {"messages": [u("Weather in Oslo?")], "tools": [WEATHER_TOOL]})
    add("tools-plain-functions", {"messages": [u("Hi")], "tools": [
        WEATHER_TOOL, {"type": "function", "function": fn("ping", "")},
        {"type": "function", "function": fn("noargs", "No arguments.", {})},
        {"type": "function", "function": fn("strict", "Has additionalProperties.", {"a": {"type": "integer"}},
                                             additionalProperties=True)}]})
    add("tools-namespace", {"messages": [u("Hi")], "tools": NAMESPACE_TOOLS})
    add("tools-deferred-function", {"messages": [u("Hi")], "tools": [
        WEATHER_TOOL, {"type": "function", "function": fn("later", "Loaded later.", {}, defer_loading=True)}]})
    add("tools-deferred-name-only", {"messages": [u("Hi")], "tools": NAMESPACE_TOOLS},
        deferred_render_mode="tool_name_only")
    add("tools-mixed-defer", {"messages": [u("Hi")], "tools": [
        {"type": "namespace", "name": "db", "defer_loading": True, "tools": [
            fn("query", "Run SQL.", {"sql": {"type": "string"}}, defer_loading=False),
            fn("drop", "Drop a table.", {"t": {"type": "string"}}, defer_loading=True)]}]})
    add("tool-call-result", {"messages": [u("Weather in Oslo?"), a("", tool_calls=[call("c1", "get_weather",
                                                                                         {"city": "Oslo"})]),
                                          {"role": "tool", "tool_call_id": "c1", "content": "-2 C"}],
                             "tools": [WEATHER_TOOL]})
    add("tool-parallel", {"messages": [u("Copenhagen or Oslo?"), a(None, reasoning_content="Call both.", tool_calls=[
        call("c1", "get_weather", {"city": "Copenhagen"}), call("c2", "get_weather", {"city": "Oslo"})]),
        {"role": "tool", "tool_call_id": "c2", "content": "-2 C"},
        {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "7.5 C"}], "tools": [WEATHER_TOOL]})
    add("tool-call-commentary", {"messages": [u("Weather?"), a("Let me check.", tool_calls=[
        call("c1", "get_weather", {"city": "Rome"})]), {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        u("And now?")], "tools": [WEATHER_TOOL]})
    add("tool-args-typed", {"messages": [u("Q"), a("", tool_calls=[call("c1", "search", {
        "q": "lamp oil", "n": 5, "x": 1.5, "exact": True, "off": False, "none": None, "towns": ["Varn", "Tor"],
        "range": {"from": "1890", "to": "1899"}, "text": "two\nlines \"quoted\" <|eot|> & <tag>", "empty": ""})]),
        {"role": "tool", "tool_call_id": "c1", "content": "[]"}], "tools": [WEATHER_TOOL]})
    add("tool-name-escaping", {"messages": [u("Q"), a("", tool_calls=[call("c1", "we\"ird<name>", {"k&y": "v"})]),
                                            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]})
    add("tool-result-unresolved", {"messages": [u("Q"), {"role": "tool", "content": "x"}]})
    add("tool-result-parts", {"messages": [u("Q"), a("", tool_calls=[call("c1", "get_weather", {"city": "A"})]),
                                           {"role": "tool", "tool_call_id": "c1", "content": [
                                               {"type": "text", "text": "part one, "},
                                               {"type": "text", "text": "part two"}]}], "tools": [WEATHER_TOOL]})
    add("json-schema", {"messages": [u("Give JSON")], "response_format": {"type": "json_schema", "json_schema": {
        "name": "p", "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}})
    add("everything", {"messages": [
        {"role": "system", "content": "System ✓"}, u([{"type": "image"}, {"type": "text", "text": "Look."}]),
        a("Checking.", reasoning_content="Need weather.", tool_calls=[call("z1", "get_weather", {"city": "Århus"})]),
        {"role": "tool", "tool_call_id": "z1", "content": "12 C"}, a("Done: 12 C.", reasoning_content="Summarize."),
        u("Thanks")], "tools": NAMESPACE_TOOLS, "reasoning_effort": "high"})
    return cases


def render_case(tok, req, kw, date):
    kw = dict(kw)
    kw.setdefault("current_date", date)
    if req.get("reasoning_effort"):
        kw["reasoning_effort"] = req["reasoning_effort"]
    if req.get("response_format"):
        kw["response_format"] = req["response_format"]
    try:
        text = tok.apply_chat_template(template_messages(req["messages"]), tools=req.get("tools"), tokenize=False,
                                       add_generation_prompt=True, **kw)
    except Exception as e:  # noqa: BLE001 - the fixture records the template's error
        return {"error": f"{type(e).__name__}: {e}", "template_kwargs": kw}
    return {"text": text, "ids": tok.encode(text, add_special_tokens=False), "template_kwargs": kw}


def template_messages(messages):
    """What the template reads: tool-call arguments as objects (vLLM parses OpenAI's JSON strings the same way)."""
    msgs = copy.deepcopy(messages)
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"] or "{}")
    return msgs


def render(tok, req):
    kw = dict(req.get("chat_template_kwargs", {}))
    if req.get("reasoning_effort"):
        kw["reasoning_effort"] = req["reasoning_effort"]
    text = tok.apply_chat_template(template_messages(req["messages"]), tools=req.get("tools"), tokenize=False,
                                   add_generation_prompt=True, **kw)
    ids = tok.encode(text, add_special_tokens=False)
    prefix = []
    if req.get("assistant_prefix"):
        # The header as the template writes it after <|start|>assistant: the ids of a past answer's header.
        full = tok.encode("<|start|>assistant" + req["assistant_prefix"], add_special_tokens=False)
        head = tok.encode("<|start|>assistant", add_special_tokens=False)
        assert full[:len(head)] == head, "the prefix changes the tokens of the generation prompt"
        prefix = full[len(head):]
    return text, ids, prefix


TOKENIZER_TEXTS = [
    "Hello, world!", "The capital of France is Paris.", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\n",
    "Numbers: 1 12 123 1234 12345 1234567", "3.14159 2,718 -42 +7 1e-5", "København, Århus og Ålborg", "Ærø ø å æ",
    "Grüße aus Köln", "naïve café résumé", "日本語のテキスト", "中文文本测试", "한국어 텍스트", "Привет, мир", "مرحبا بالعالم",
    "emoji 🙂👍🏽🚀", "def f(x):\n    return x * 2\n", "if (a && b) { c++; }", "<html><body>hi</body></html>",
    "<|start|>assistant to=self<|message|>x<|eom|>", "< |start|> escaped", "<atem:function_calls>\n<atem:invoke "
    "name=\"f\">\n<atem:parameter name=\"a\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    "to=user to=self to=commentary to=get_weather", "<tool_output name=\"x\">\n{}\n</tool_output>", "a" * 64,
    "\u00a0non-breaking\u2009thin", "snake_case CamelCase kebab-case", "https://example.com/path?q=1&r=2",
    "user@example.org", "C:\\Windows\\path", "x" * 7 + " " + "y" * 9, "ÅÄÖ åäö", "Ελληνικά", "עברית", "हिन्दी",
    "\r\nwindows line\r\n", "  \n  \n", "!!!???...", "{\"key\": [1, 2, 3]}", "SELECT * FROM t WHERE id = 7;",
    "It's a dog's life; isn't it?", "’curly’ “quotes”", "—dash–en", "ﬁ ligature", "Ⅻ roman", "½ ¾ ⅓",
    "Reasoning strength: 512.", "Muse Glimmer 1.5", "", " ", "\n",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the checkpoint directory (tokenizer and chat_template.jinja)")
    ap.add_argument("--mistral5", required=True, help="the Mistral 5 fixtures directory (long texts, images)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--date", default=DATE, help="current_date for the template")
    ap.add_argument("--long-1m", action="store_true", help="also the ~1M-token smoke fixture long-1m")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    m5, out = pathlib.Path(args.mistral5), pathlib.Path(args.out)
    fixtures = text_fixtures()
    longs, answers = long_fixtures(m5)
    fixtures += longs
    if args.long_1m:
        fx1m, ans1m = long_1m(tok, m5)
        fixtures.append(fx1m)
        answers[fx1m[0]] = ans1m
    vis, vans = image_fixtures(m5, out / "images")
    fixtures += vis
    answers.update(vans)
    for name, req in fixtures:
        req.setdefault("chat_template_kwargs", {})["current_date"] = args.date
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        text, ids, prefix = render(tok, req)
        (d / "request.json").write_text(json.dumps({"name": name, **req}, ensure_ascii=False, indent=1) + "\n")
        rec = {"renderer": "chat_template.jinja via transformers", "prompt_ids": ids + prefix,
               "template_ids": ids, "assistant_prefix_ids": prefix,
               "images": sum(1 for i in ids if i == tok.convert_tokens_to_ids("<|patch|>"))}
        (d / "prompt.json").write_text(json.dumps(rec) + "\n")
        (d / "prompt.txt").write_text(text + (req.get("assistant_prefix") or ""))
        print(f"{name:20s} prompt {len(ids) + len(prefix):7d} tokens" + (f", {rec['images']} images" if rec["images"] else ""))
    pairs = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in TOKENIZER_TEXTS]
    (out / "tokenizer-ids.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=0) + "\n")
    (out / "answers.json").write_text(json.dumps(answers, indent=1) + "\n")
    renders = []
    for name, req, kw in render_cases():
        renders.append({"name": name, "request": req, **render_case(tok, req, kw, args.date)})
    with open(out / "renders.json", "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in renders) + "\n]\n")
    print(f"{len(renders)} render cases, {sum('error' in r for r in renders)} rejected by the template")


if __name__ == "__main__":
    main()
