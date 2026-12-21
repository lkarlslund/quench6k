#!/usr/bin/env python3
"""Muse Glimmer 1.5 chat-level fixtures from vLLM's OpenAI server with the muse_glimmer reasoning and tool parsers:
what a client sees (reasoning, content, tool_calls, finish_reason) for the token ids the model generated, for
testing an engine's output parsing and chat rendering.

Start the server first (greedy, BF16 KV cache, no prefix caching, as the oracle runs), for example:

    vllm serve <NVFP4 checkpoint> --served-model-name muse --host 127.0.0.1 --port 8011 --enforce-eager \
        --max-model-len 100352 --max-num-seqs 1 --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
        --kv-cache-dtype auto --limit-mm-per-prompt '{"image": 4, "video": 0}' --generation-config auto \
        --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer

Conversations: every fixture of muse_fixtures.py that goes through a chat request (not think-off, which is
generated from token ids), plus extra tool-calling cases below. Each request is sent twice: plain (the parsed message,
the prompt and completion token ids via vLLM's `return_token_ids`) and streamed (the deltas joined), so the
streaming parser can be checked against the plain one. vLLM's greedy decode is not bit-reproducible, so the
streamed request is repeated (up to 3 times) until its tokens equal the plain response's.

Writes <out>/<name>.json per conversation and <out>/server.json (the server's /v1/models and /version answers).
With --model the raw completion text (special tokens kept) is decoded next to the ids.

    python -I tools/ref/muse_chat_fixtures.py --fixtures out/muse/fixtures --out out/muse/oracle/chat \
        --base-url http://127.0.0.1:8011 [--model <checkpoint>]
"""
import argparse
import base64
import copy
import json
import pathlib
import sys
import time
import urllib.request

DATE = "2026-12-01"

SEARCH_TOOL = {"type": "function", "function": {
    "name": "search_archive", "description": "Search the harbour archive.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search words"},
        "towns": {"type": "array", "items": {"type": "string"}, "description": "Towns to search in"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        "exact": {"type": "boolean"},
        "date_range": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}}}},
        "required": ["query"]}}}
TIME_TOOL = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current local time of the user.", "parameters": {
        "type": "object", "properties": {}}}}
WRITE_TOOL = {"type": "function", "function": {
    "name": "write_file", "description": "Write a text file.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string", "description": "The full file content"}},
        "required": ["path", "content"]}}}


def extra_conversations(weather):
    """Tool-calling cases beyond the oracle fixtures: several calls, typed arguments, no arguments, multi-line
    string arguments, commentary before a call, a second round after results."""
    u = lambda c: {"role": "user", "content": c}  # noqa: E731
    return [
        ("tool-three-cities", {"messages": [u("Get the current weather in Copenhagen, Oslo and Stockholm, in celsius.")],
                               "tools": [weather], "reasoning_effort": "low", "max_tokens": 512}),
        ("tool-typed-args", {"messages": [u("Search the archive for 'lamp oil' deliveries in Varnholm and Tormark, "
                                            "exact matches only, at most 5 results, between 1890-01-01 and "
                                            "1899-12-31.")],
                             "tools": [SEARCH_TOOL], "reasoning_effort": "low", "max_tokens": 512}),
        ("tool-no-args", {"messages": [u("What time is it for me right now?")],
                          "tools": [TIME_TOOL, weather], "reasoning_effort": "low", "max_tokens": 256}),
        ("tool-multiline", {"messages": [u("Create hello.py containing a Python program that prints 'Hello' and then "
                                           "the numbers 1 to 3, one per line.")],
                            "tools": [WRITE_TOOL], "reasoning_effort": "low", "max_tokens": 512}),
        ("tool-commentary", {"messages": [
            {"role": "system", "content": "Before you call a tool, tell the user in one short sentence what you are "
                                          "about to do."},
            u("What's the weather like in Aarhus?")], "tools": [weather], "reasoning_effort": "low", "max_tokens": 384}),
        ("tool-second-round", {"messages": [
            u("Is it warmer in Copenhagen or in Oslo right now? Use celsius."),
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_a1", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": "Copenhagen", "unit": "celsius"})}}]},
            {"role": "tool", "tool_call_id": "call_a1", "content": json.dumps(
                {"city": "Copenhagen", "temperature": 7.5, "unit": "celsius", "sky": "overcast"})}],
            "tools": [weather], "reasoning_effort": "low", "max_tokens": 384}),
        ("no-tools-medium", {"messages": [u("Name three Danish islands and one fact about each.")],
                             "reasoning_effort": "medium", "max_tokens": 768}),
        ("default-effort", {"messages": [u("What is 2 + 2?")], "max_tokens": 1024}),
    ]


def post(url, body, stream=False, timeout=1800):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(r, timeout=timeout)
    if not stream:
        return json.loads(resp.read())
    events = []
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        events.append(json.loads(data))
    return events


def join_stream(events):
    """The streamed deltas joined into one message (tool-call deltas merged by index)."""
    msg = {"reasoning": "", "content": "", "tool_calls": [], "token_ids": []}
    finish = None
    for ev in events:
        for ch in ev.get("choices", []):
            msg["token_ids"] += ch.get("token_ids") or []
            d = ch.get("delta", {})
            for k in ("reasoning", "reasoning_content"):
                if d.get(k):
                    msg["reasoning"] += d[k]
            if d.get("content"):
                msg["content"] += d["content"]
            for tc in d.get("tool_calls") or []:
                i = tc.get("index", 0)
                while len(msg["tool_calls"]) <= i:
                    msg["tool_calls"].append({"id": None, "name": "", "arguments": ""})
                t = msg["tool_calls"][i]
                t["id"] = tc.get("id") or t["id"]
                f = tc.get("function") or {}
                t["name"] += f.get("name") or ""
                t["arguments"] += f.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    msg["finish_reason"] = finish
    return msg


def to_openai(req, img_dir):
    msgs = copy.deepcopy(req["messages"])
    for m in msgs:
        if isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if p.get("type") == "image":
                    data = base64.b64encode((img_dir / p["file"]).read_bytes()).decode()
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
                else:
                    parts.append(p)
            m["content"] = parts
    return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", required=True, help="directory written by muse_fixtures.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--served-model", default="muse")
    ap.add_argument("--model", help="checkpoint directory, to decode the raw completion text")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=["long-1m"])
    ap.add_argument("--date", default=DATE)
    args = ap.parse_args()
    fx_root, out = pathlib.Path(args.fixtures), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = None
    if args.model:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
    convs = []
    weather = None
    for d in sorted(p for p in fx_root.iterdir() if (p / "request.json").exists()):
        req = json.loads((d / "request.json").read_text())
        req.pop("name", None)
        if req.get("assistant_prefix"):
            continue
        weather = weather or next(iter(req.get("tools") or []), None)
        convs.append((d.name, req))
    convs += extra_conversations(weather)
    if args.only:
        convs = [c for c in convs if c[0] in args.only]
    convs = [c for c in convs if c[0] not in args.skip]
    base = args.base_url.rstrip("/")
    info = {}
    for path in ("/version", "/v1/models"):
        try:
            info[path] = json.loads(urllib.request.urlopen(base + path, timeout=30).read())
        except Exception as e:  # noqa: BLE001 - informational only
            info[path] = repr(e)
    (out / "server.json").write_text(json.dumps(info, indent=1) + "\n")
    for name, req in convs:
        if (out / f"{name}.json").exists():
            continue
        body = {"model": args.served_model, "messages": to_openai(req, fx_root / "images"), "temperature": 0.0,
                "max_tokens": req.get("max_tokens", 256), "return_token_ids": True,
                "chat_template_kwargs": dict(req.get("chat_template_kwargs", {}), current_date=args.date)}
        if req.get("tools"):
            body["tools"] = req["tools"]
        if req.get("reasoning_effort"):
            body["reasoning_effort"] = req["reasoning_effort"]
        t0 = time.time()
        try:
            r = post(base + "/v1/chat/completions", body)
            # vLLM's greedy decode is not bit-reproducible (near-ties flip between requests), so the streamed
            # request is repeated until it produced the same tokens; only then is the parser comparison meaningful.
            for attempt in range(1, 4):
                stream = join_stream(post(base + "/v1/chat/completions", dict(body, stream=True), stream=True))
                if stream["token_ids"] == r["choices"][0].get("token_ids"):
                    break
        except urllib.error.HTTPError as e:
            rec = {"name": name, "request": req, "error": {"status": e.code, "body": e.read().decode()}}
            (out / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
            print(f"{name}: HTTP {e.code}", file=sys.stderr)
            continue
        ch = r["choices"][0]
        rec = {"name": name, "request": dict(req, chat_template_kwargs=body["chat_template_kwargs"]),
               "prompt_token_ids": r.get("prompt_token_ids") or ch.get("prompt_token_ids"),
               "completion_token_ids": ch.get("token_ids"),
               "message": ch["message"], "finish_reason": ch.get("finish_reason"), "usage": r.get("usage"),
               "stream": stream, "stream_attempts": attempt, "seconds": round(time.time() - t0, 1)}
        if tok is not None and rec["completion_token_ids"]:
            rec["completion_text"] = tok.decode(rec["completion_token_ids"], skip_special_tokens=False)
        m = ch["message"]
        reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
        calls = [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]
        s = rec["stream"]
        rec["stream_same_tokens"] = s["token_ids"] == rec["completion_token_ids"]
        rec["stream_matches"] = (s["reasoning"] == reasoning and s["content"] == (m.get("content") or "")
                                 and [(t["name"], t["arguments"]) for t in s["tool_calls"]] == calls)
        (out / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
        print(f"{name:22s} {len(rec['completion_token_ids'] or [])} tokens, {ch.get('finish_reason')}, reasoning "
              f"{len(reasoning)} chars, content {len(m.get('content') or '')} chars, {len(calls)} tool calls "
              f"{calls[:3]}, stream matches: {rec['stream_matches']} (same tokens: {rec['stream_same_tokens']})", file=sys.stderr)


if __name__ == "__main__":
    main()
