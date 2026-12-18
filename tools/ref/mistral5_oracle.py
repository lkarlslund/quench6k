#!/usr/bin/env python3
"""Mistral 5 Nano oracle runs ("chats") on the vLLM fork the model was published with: one process loads the model
once and works through the fixtures written by mistral5_fixtures.py, shortest first, writing each result as soon as
it is done (a rerun skips fixtures whose results exist, so a run cut short resumes).

Per fixture <out>/<name>/:
- chat.json: the prompt token ids vLLM rendered (checked against the fixture's mistral_common ids), the greedy
  completion ids and text, the top-20 log-probabilities at every generated position, timings.
- sequence.json: {prompt_len, tokens = prompt + greedy completion}, the input of the teacher-forced references.
- fork.{bin,json}: teacher-forced distributions over the whole sequence in the oracle.distributions/1 format
  (log-probabilities, so lse is 0), from a second prefill of prompt + completion with prompt log-probabilities.
- image-N.npy (vision fixtures): copied from the fixture, the preprocessed arrays the reference reads.

Optional: `--mtp` runs generation with the fork's 3-step MTP speculation and records the acceptance counters;
`--dump <fixture> ...` saves the residual streams after every block of the teacher-forced pass (needs
VLLM_ENABLE_V1_MULTIPROCESSING=0 so the model lives in this process).

    python -I tools/ref/mistral5_oracle.py --model $M --fixtures out/mistral5/fixtures --out out/mistral5/oracle/fork
"""
import argparse
import base64
import io
import json
import math
import pathlib
import shutil
import struct
import sys
import time

TOP_K = 32
GEN_TOP = 20


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load_messages(fx):
    """The fixture's OpenAI-style messages with image file names replaced by data URLs."""
    req = json.loads((fx / "request.json").read_text())
    msgs = []
    for m in req["messages"]:
        m = dict(m)
        if isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if p.get("type") == "image":
                    data = base64.b64encode((fx / "images" / p["file"]).read_bytes()).decode()
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
                else:
                    parts.append(p)
            m["content"] = parts
        msgs.append(m)
    return req, msgs


def image_list(req, fx):
    from PIL import Image
    out = []
    for m in req["messages"]:
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image":
                    out.append(Image.open(io.BytesIO((fx / "images" / p["file"]).read_bytes())).convert("RGB"))
    return out


def write_dist(stem, tokens, plp, prompt_len, meta):
    """oracle.distributions/1 from vLLM prompt log-probabilities (entry i: token i given tokens < i)."""
    positions = len(tokens) - 1
    lse, target, ids, vals = [], [], [], []
    for j in range(positions):
        d = plp[j + 1]
        want = tokens[j + 1]
        ranked = sorted(((t, lp.logprob) for t, lp in d.items() if lp.rank is not None and lp.rank <= TOP_K),
                        key=lambda x: -x[1])[:TOP_K]
        ranked += [(-1, -math.inf)] * (TOP_K - len(ranked))
        lse.append(0.0)
        target.append(d[want].logprob)
        ids.extend(t for t, _ in ranked)
        vals.extend(v for _, v in ranked)
    with open(stem.with_suffix(".bin"), "wb") as fh:
        fh.write(struct.pack(f"<{positions}f", *lse))
        fh.write(struct.pack(f"<{positions}f", *target))
        fh.write(struct.pack(f"<{positions * TOP_K}i", *ids))
        fh.write(struct.pack(f"<{positions * TOP_K}f", *vals))
    meta = dict(meta, format="oracle.distributions/1", mode="teacher_forced", positions=positions,
                prompt_len=prompt_len, top_k=TOP_K)
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


class StreamDumper:
    """Forward hooks on the decoder blocks that keep the residual streams (output 0) of every call."""

    def __init__(self, llm):
        self.llm = llm

        def install(model):
            store = {"on": False, "chunks": {}}
            inner = model.model
            for i in range(inner.start_layer, inner.end_layer):
                def hook(mod, args, out, i=i):
                    if store["on"]:
                        store["chunks"].setdefault(i, []).append(out[0].detach().float().cpu())
                inner.layers[i].register_forward_hook(hook)
            model._q6k_dump = store
            return True

        llm.apply_model(install)

    def set(self, on):
        def f(model):
            model._q6k_dump["on"] = on
            if on:
                model._q6k_dump["chunks"] = {}
        self.llm.apply_model(f)

    def save(self, d):
        import numpy as np
        import torch

        def f(model):
            return {i: torch.cat(c).numpy() for i, c in model._q6k_dump["chunks"].items()}
        res = self.llm.apply_model(f)[0]
        d.mkdir(parents=True, exist_ok=True)
        for i, a in sorted(res.items()):
            np.save(d / f"streams-{i:02d}.npy", a.astype(np.float32))
        return len(res)


def metrics_delta(m0, m1):
    """Speculative-decoding counters (names containing 'spec_decode') after minus before."""
    def flat(ms):
        d = {}
        for m in ms:
            if "spec_decode" not in m.name:
                continue
            if hasattr(m, "values"):
                for i, v in enumerate(m.values):
                    d[f"{m.name}[{i}]"] = v
            elif hasattr(m, "value"):
                d[m.name] = m.value
        return d
    a, b = flat(m0), flat(m1)
    return {k: b[k] - a.get(k, 0) for k in b}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixtures", required=True, help="directory written by mistral5_fixtures.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="fixture names (default: all, shortest first)")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--max-model-len", type=int, default=102400)
    ap.add_argument("--max-batched", type=int, default=8192, help="max_num_batched_tokens (prefill chunk)")
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--mtp", action="store_true", help="generate with 3-step MTP speculation, record acceptance")
    ap.add_argument("--no-teacher", action="store_true", help="skip the teacher-forced pass")
    ap.add_argument("--dump", nargs="*", default=[], help="fixtures whose block streams to save (teacher pass)")
    ap.add_argument("--load-only", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    fx_root, out_root = pathlib.Path(args.fixtures), pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    names = args.only or [p.name for p in fx_root.iterdir() if (p / "request.json").exists()]
    names = [n for n in names if n not in args.skip]
    plen = {n: len(json.loads((fx_root / n / "prompt.json").read_text())["prompt_ids"]) for n in names}
    names.sort(key=lambda n: plen[n])
    suffix = "-mtp" if args.mtp else ""
    todo = [n for n in names if not (out_root / n / f"chat{suffix}.json").exists()
            or (not args.no_teacher and not args.mtp and not (out_root / n / "fork.bin").exists())
            or (n in args.dump and not (out_root / n / "streams").exists())]
    log(f"{len(todo)} of {len(names)} fixtures to do: {todo}")
    if not todo and not args.load_only:
        return

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kw = dict(model=args.model, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
              enforce_eager=True, max_model_len=args.max_model_len, max_num_batched_tokens=args.max_batched,
              max_num_seqs=1, gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=False,
              max_logprobs=TOP_K, limit_mm_per_prompt={"image": 4})
    if args.mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}
    llm = LLM(**kw)
    t_load = time.time() - t_start
    log(f"model loaded in {t_load:.1f}s")
    (out_root / f"load{suffix}.json").write_text(json.dumps({"load_seconds": round(t_load, 1), "engine": kw},
                                                            indent=1) + "\n")
    if args.load_only:
        return
    dumper = StreamDumper(llm) if args.dump else None

    for n in todo:
        fx, od = fx_root / n, out_root / n
        od.mkdir(parents=True, exist_ok=True)
        req, msgs = load_messages(fx)
        want_ids = json.loads((fx / "prompt.json").read_text())["prompt_ids"]
        chat_path = od / f"chat{suffix}.json"
        if not chat_path.exists():
            sp = SamplingParams(temperature=0.0, max_tokens=req.get("max_tokens", 256), logprobs=GEN_TOP)
            ctk = {"reasoning_effort": req["reasoning_effort"]} if req.get("reasoning_effort") else None
            m0 = llm.get_metrics() if args.mtp else None
            t0 = time.time()
            out = llm.chat(msgs, sp, use_tqdm=False, tools=req.get("tools"), chat_template_kwargs=ctk)[0]
            secs = time.time() - t0
            c = out.outputs[0]
            gen = []
            for tid, d in zip(c.token_ids, c.logprobs):
                top = sorted(((t, lp.logprob) for t, lp in d.items() if lp.rank is not None and lp.rank <= GEN_TOP),
                             key=lambda x: -x[1])
                gen.append({"id": tid, "logprob": d[tid].logprob, "top": [[t, v] for t, v in top]})
            rec = {"fixture": n, "prompt_ids": list(out.prompt_token_ids),
                   "prompt_matches_fixture": list(out.prompt_token_ids) == want_ids,
                   "completion_ids": list(c.token_ids), "text": c.text, "finish_reason": c.finish_reason,
                   "seconds": round(secs, 2), "generated": gen}
            if args.mtp:
                rec["spec_metrics"] = metrics_delta(m0, llm.get_metrics())
            chat_path.write_text(json.dumps(rec) + "\n")
            log(f"{n}: prompt {len(out.prompt_token_ids)} (matches fixture: {rec['prompt_matches_fixture']}), "
                f"{len(c.token_ids)} generated in {secs:.1f}s, {c.finish_reason}: {c.text[:120]!r}")
        if args.mtp or args.no_teacher:
            continue
        rec = json.loads(chat_path.read_text())
        tokens = rec["prompt_ids"] + rec["completion_ids"]
        prompt_len = len(rec["prompt_ids"])
        (od / "sequence.json").write_text(json.dumps({"prompt_len": prompt_len, "tokens": tokens}) + "\n")
        for p in sorted(fx.glob("image-*.npy")):
            shutil.copy(p, od / p.name)
        need_tf = not (od / "fork.bin").exists()
        need_dump = n in args.dump and not (od / "streams").exists()
        if need_tf or need_dump:
            prompt = TokensPrompt(prompt_token_ids=tokens)
            imgs = image_list(req, fx)
            if imgs:
                prompt["multi_modal_data"] = {"image": imgs}
            if need_dump:
                dumper.set(True)
            t0 = time.time()
            o = llm.generate([prompt], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=TOP_K),
                             use_tqdm=False)[0]
            secs = time.time() - t0
            if need_dump:
                dumper.set(False)
                k = dumper.save(od / "streams")
                log(f"{n}: saved streams of {k} blocks")
            if list(o.prompt_token_ids) != tokens:
                log(f"{n}: WARNING the teacher-forced prompt was changed by the renderer "
                    f"({len(o.prompt_token_ids)} vs {len(tokens)} ids)")
            write_dist(od / "fork", list(o.prompt_token_ids), o.prompt_logprobs, prompt_len,
                       {"engine": "vllm-mistral5-fork", "seconds": round(secs, 2)})
            log(f"{n}: teacher-forced {len(tokens)} tokens in {secs:.1f}s")
    log(f"total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
