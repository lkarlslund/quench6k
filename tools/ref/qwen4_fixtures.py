#!/usr/bin/env python3
"""Qwen4-35B-A3B versions of the oracle fixtures: each fixture's conversation and completion re-rendered with
the checkpoint's compatibility chat template (tokenizer-compat/chat_template.jinja: the completion as the
assistant turn, its thinking as reasoning_content and the rest as content; the tool fixture's tools passed as
`tools`) and tokenized with tokenizer-compat/tokenizer.json, as `quench6k serve` renders and tokenizes them.

The completions were written by another model, so they serve as teacher-forced text. A completion that ends
with the end of its turn keeps that <|im_end|> as its last token; one that was cut off ends where its text
ends.

    python3 -I tools/ref/qwen4_fixtures.py --model <checkpoint> --qwen <Flash-Next checkpoint> --out out/qwen4-fixtures
"""
import argparse
import json
import pathlib
import re

import jinja2
from tokenizers import Tokenizer

TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>\n?", re.S)
TOOLS = re.compile(r"^(.*?)# Tools\n.*?<tools>\n(.*?)\n</tools>.*$", re.S)


def render(template, messages, thinking, tools=None, generation_prompt=False):
    # As transformers' apply_chat_template renders templates; {% generation %} marks only render their body.
    for tag in ("{%- generation -%}", "{%- endgeneration -%}"):
        template = template.replace(tag, "")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def tojson(v, ensure_ascii=False, sort_keys=False, separators=None, indent=None):
        return json.dumps(v, ensure_ascii=ensure_ascii, sort_keys=sort_keys, separators=separators, indent=indent)

    def raise_exception(msg):
        raise RuntimeError(msg)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    kw = {"tools": tools} if tools else {}
    return env.from_string(template).render(messages=messages, add_generation_prompt=generation_prompt,
                                            enable_thinking=thinking, **kw)


def build(name, tok, template, messages, reply, thinking, tools, finished, out_dir):
    """Write <out_dir>/<name>/sequence.json: the prompt (generation prompt) then the reply's tokens."""
    prompt = render(template, messages, thinking, tools, generation_prompt=True)
    full = render(template, messages + [reply], thinking, tools)
    if finished:
        full = full[:full.rindex("<|im_end|>") + len("<|im_end|>")]
    else:
        body = (reply.get("content") or reply.get("reasoning_content")).rstrip()
        tail = body[-48:]
        full = full[:full.rindex(tail) + len(tail)]
    if not full.startswith(prompt):
        raise SystemExit(f"{name}: the conversation's text does not start with the prompt's")
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    ids = tok.encode(full, add_special_tokens=False).ids
    if ids[:len(p_ids)] != p_ids:
        raise SystemExit(f"{name}: the conversation's tokens do not start with the prompt's")
    out = pathlib.Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "sequence.json").write_text(json.dumps({
        "generator": f"text of oracle/fixtures/{name}, Qwen4 compatibility template and tokenizer",
        "prompt_len": len(p_ids), "tokens": ids}) + "\n")
    (out / "fixture.json").write_text(json.dumps({"name": name, "prompt_ids": p_ids}) + "\n")
    print(f"{name:14s} prompt {len(p_ids):6d} completion {len(ids) - len(p_ids):5d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--qwen", required=True, help="checkpoint with the tokenizer.json of the fixtures")
    ap.add_argument("--fixtures", default="oracle/fixtures")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    compat = pathlib.Path(args.model) / "tokenizer-compat"
    tok = Tokenizer.from_file(str(compat / "tokenizer.json"))
    qwen = Tokenizer.from_file(str(pathlib.Path(args.qwen) / "tokenizer.json"))
    template = (compat / "chat_template.jinja").read_text()
    for d in sorted(pathlib.Path(args.fixtures).iterdir()):
        if not (d / "spec.json").exists():
            continue
        spec = json.loads((d / "spec.json").read_text())
        seq = json.loads((d / "sequence.json").read_text())
        thinking = bool(spec.get("enable_thinking"))
        messages, tools = [], None
        for role, body in TURN.findall(spec["text"]):
            if role == "assistant":
                body = re.sub(r"^<think>.*?</think>\s*", "", body, flags=re.S)
            if role == "system" and (m := TOOLS.match(body)):
                tools = [json.loads(line) for line in m.group(2).splitlines() if line.strip()]
                body = m.group(1).strip()
            if role == "system":
                # The Flash-Next template's reasoning-effort instruction: the Qwen4 template writes its own.
                body = re.sub(r"^Reasoning effort is set to \w+\.[^\n]*\s*", "", body)
            if role == "system" and not body:
                continue
            messages.append({"role": role, "content": body})
        completion = qwen.decode(seq["tokens"][seq["prompt_len"]:], skip_special_tokens=False)
        finished = "<|im_end|>" in completion or "<|endoftext|>" in completion
        completion = completion.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        # Thinking fixtures' completions start inside the thinking (the prompt opens it).
        completion = re.sub(r"^\s*<think>", "", completion)
        if thinking:
            reasoning, closed, answer = completion.partition("</think>")
        else:
            reasoning, closed, answer = "", "", re.sub(r"^\s*</think>", "", completion)
        reply = {"role": "assistant", "content": answer.strip()}
        if reasoning.strip():
            reply["reasoning_content"] = reasoning.strip()
        if thinking and not closed:
            finished = False
        build(d.name, tok, template, messages, reply, thinking, tools, finished, args.out)


if __name__ == "__main__":
    main()
