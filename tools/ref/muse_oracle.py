#!/usr/bin/env python3
"""Muse Glimmer 1.5 oracle runs on vLLM: one process loads the NVFP4 package once and works through the fixtures
written by muse_fixtures.py, shortest first, writing each result as soon as it is done (a rerun skips fixtures whose
results exist, so a run cut short resumes).

The engine is vLLM's plain serving path: the package's own ModelOpt quantization config (W4A4 NVFP4 MLPs with their
static input scales, W4A16 attention projections, embeddings and lm_head), a BF16 KV cache (`kv_cache_dtype=auto`;
the package's kv_cache_quant_algo is null), no prefix caching, eager mode (no torch.compile fusions, no CUDA graphs),
one sequence at a time.

Per fixture <out>/<name>/:
- chat.json: the prompt token ids vLLM rendered (checked against the fixture's template ids), the greedy completion
  ids and text (special tokens kept, so the channel markup shows), the top-20 log-probabilities at every generated
  position, timings.
- sequence.json: {prompt_len, tokens = prompt + greedy completion}, the input of the teacher-forced pass.
- vllm.{bin,json}: teacher-forced distributions over the whole sequence in the oracle.distributions/1 format of
  mistral5_compare.py (top-32 log-probabilities and the target token's, so lse is 0), from a second prefill of
  prompt + completion with prompt log-probabilities.

- image-N-{pixel_values,grid_thw,embeds}.npy (image fixtures, N in prompt order; also once per image file under
  <out>/images/<file stem>/ with meta.json): what vLLM's processor fed the vision tower (pixel_values [patches, 1176]
  as float32, the dtype it had is in meta.json; grid_thw [t, h, w] in 14-px patches) and the projected image rows
  [h*w/4, 6656] that replace the <|patch|> tokens, captured during generation.
- load.json: engine arguments, package versions and the logits dtype.

Run-to-run floor: run a second process into another directory with `--sequence-from <first run>`: it generates its
own greedy completion (chat.json, to see whether greedy output repeats) and teacher-forces the first run's sequence,
so its vllm.bin scores the same tokens. `--repeats N` adds N-1 teacher-forced repeats in the same process
(vllm-rep1.bin, ...).

Fixtures with `assistant_prefix_ids` (think-off) are generated from their token ids, not through a chat request.

Optional: `--dflash DRAFTER` generates with the DFlash2 drafter (15 speculative tokens unless --spec-tokens) and
records the acceptance counters in chat-dflash.json (a speed reference only; `--sampled` samples at temperature 1,
top_p 0.95, top_k 64, seed 0 into chat-dflash-sampled.json); `--dump <fixture> ...` saves the
residual stream after every decoder layer of the teacher-forced pass to <out>/<name>/streams/ .

Hooks and probes run in this process: the script sets VLLM_ENABLE_V1_MULTIPROCESSING=0 unless it is set.

    python -I tools/ref/muse_oracle.py --model $M --fixtures out/muse/fixtures --out out/muse/oracle/vllm
"""
import argparse
import base64
import io
import json
import math
import os
import pathlib
import shutil
import struct
import sys
import time
import traceback

TOP_K = 32
GEN_TOP = 20
STEM = "vllm"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def image_path(fx, name):
    p = fx / "images" / name
    return p if p.exists() else fx.parent / "images" / name


def load_messages(fx):
    """The fixture's OpenAI-style messages with image file names replaced by data URLs."""
    req = json.loads((fx / "request.json").read_text())
    msgs = []
    for m in req["messages"]:
        m = dict(m)
        # vLLM's chat parser reads past reasoning from `reasoning` only (its OpenAI server renames
        # reasoning_content to reasoning before parsing; LLM.chat does not, and would drop it).
        if m.get("reasoning_content") is not None and m.get("reasoning") is None:
            m["reasoning"] = m.pop("reasoning_content")
        if isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if p.get("type") == "image":
                    data = base64.b64encode(image_path(fx, p["file"]).read_bytes()).decode()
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
                    out.append(Image.open(io.BytesIO(image_path(fx, p["file"]).read_bytes())).convert("RGB"))
    return out


def chat_kwargs(req):
    k = dict(req.get("chat_template_kwargs", {}))
    if req.get("reasoning_effort"):
        k["reasoning_effort"] = req["reasoning_effort"]
    return k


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
    """Forward hooks on the text decoder layers that keep their outputs (the residual stream) of every call."""

    def __init__(self, llm):
        self.llm = llm

        def install(model):
            import torch
            store = {"on": False, "chunks": {}}
            layers = None
            for name, mod in model.named_modules():
                if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and "vision" not in name:
                    layers = mod
                    break

            def keep(i):
                def hook(mod, args, out):
                    if store["on"]:
                        # The layer returns (stream, residual): the stream after the layer already includes the
                        # residual; the second value is the stream after the attention half.
                        s = out[0] if isinstance(out, tuple) else out
                        store["chunks"].setdefault(f"streams-{i:02d}", []).append(s.detach().float().cpu())
                return hook

            for i, layer in enumerate(layers):
                layer.register_forward_hook(keep(i))
            model._q6k_dump = store
            return len(layers)

        log(f"stream hooks on {llm.apply_model(install)[0]} layers")

    def set(self, on):
        def f(model):
            model._q6k_dump["on"] = on
            if on:
                model._q6k_dump["chunks"] = {}
        self.llm.apply_model(f)

    def save(self, d, rows):
        import numpy as np
        import torch

        def f(model):
            res = {k: torch.cat(c)[:rows].numpy() for k, c in model._q6k_dump["chunks"].items()}
            model._q6k_dump["chunks"] = {}
            return res
        res = self.llm.apply_model(f)[0]
        d.mkdir(parents=True, exist_ok=True)
        for k, a in sorted(res.items()):
            np.save(d / f"{k}.npy", a.astype(np.float32))
        return len(res)


class VisionCapture:
    """Hooks that keep what the vision tower received (pixel_values, grid_thw) and the projected image rows (after the
    weightless RMSNorm, the rows that replace the <|patch|> tokens), per encoder call."""

    def __init__(self, llm):
        self.llm = llm

        def install(model):
            store = {"on": False, "calls": []}

            def pre(mod, args, kwargs):
                if store["on"]:
                    pv, grid = args[0], args[1]
                    store["calls"].append({"pixel_values": pv.detach().float().cpu(), "dtype": str(pv.dtype),
                                           "grid_thw": grid.detach().cpu(), "embeds": None})

            def post(mod, args, out):
                if store["on"] and store["calls"] and store["calls"][-1]["embeds"] is None:
                    store["calls"][-1]["embeds"] = out.detach().float().cpu()
                    store["calls"][-1]["embeds_dtype"] = str(out.dtype)

            model.vision_encoder.register_forward_pre_hook(pre, with_kwargs=True)
            model.perception_emb_norm.register_forward_hook(post)
            model._q6k_vision = store
            return True

        llm.apply_model(install)

    def set(self, on):
        def f(model):
            model._q6k_vision["on"] = on
            if on:
                model._q6k_vision["calls"] = []
        self.llm.apply_model(f)

    def take(self):
        def f(model):
            calls = model._q6k_vision["calls"]
            model._q6k_vision["calls"] = []
            return calls
        return self.llm.apply_model(f)[0]


def split_images(calls, merge=4):
    """Per image: (pixel_values [patches, 1176], grid_thw [3], embeds [tokens, 6656]) from the encoder calls."""
    out = []
    for c in calls:
        grids = c["grid_thw"].reshape(-1, 3)
        p0 = e0 = 0
        for g in grids:
            n = int(g.prod())
            out.append({"pixel_values": c["pixel_values"][p0:p0 + n], "grid_thw": g, "embeds":
                        c["embeds"][e0:e0 + n // merge], "dtype": c["dtype"], "embeds_dtype": c.get("embeds_dtype")})
            p0, e0 = p0 + n, e0 + n // merge
    return out


def save_images(n, req, calls, out_root, od):
    """Store each image of the fixture once under <out>/images/<file stem>/ (the encoder cache can skip an image
    another fixture already encoded), and copy them in prompt order into the fixture directory as image-N-*.npy."""
    import numpy as np
    files = [p["file"] for m in req["messages"] if isinstance(m.get("content"), list)
             for p in m["content"] if p.get("type") == "image"]
    uniq = list(dict.fromkeys(files))
    got = split_images(calls)
    missing = [f for f in uniq if not (out_root / "images" / pathlib.Path(f).stem / "embeds.npy").exists()]
    if len(got) == len(files):
        pairs = list(zip(files, got))
    elif len(got) == len(uniq):
        pairs = list(zip(uniq, got))
    elif len(got) == len(missing):
        pairs = list(zip(missing, got))
    else:
        log(f"{n}: WARNING {len(got)} encoded images for {len(files)} in the prompt ({len(missing)} not stored yet)")
        pairs = []
    for f, im in pairs:
        d = out_root / "images" / pathlib.Path(f).stem
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "pixel_values.npy", im["pixel_values"].numpy().astype(np.float32))
        np.save(d / "grid_thw.npy", im["grid_thw"].numpy().astype(np.int64))
        np.save(d / "embeds.npy", im["embeds"].numpy().astype(np.float32))
        (d / "meta.json").write_text(json.dumps({"file": f, "pixel_values_dtype": im["dtype"],
                                                 "embeds_dtype": im["embeds_dtype"],
                                                 "grid_thw": im["grid_thw"].tolist()}) + "\n")
    for i, f in enumerate(files):
        d = out_root / "images" / pathlib.Path(f).stem
        for k in ("pixel_values", "grid_thw", "embeds"):
            if (d / f"{k}.npy").exists():
                shutil.copy(d / f"{k}.npy", od / f"image-{i}-{k}.npy")
    log(f"{n}: images {[(f, list(im['grid_thw'].tolist())) for f, im in pairs]}")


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


def collapse_images(ids, image_ids):
    """Prompt ids with each run of image-related tokens replaced by one marker (to compare with template ids)."""
    out = []
    for t in ids:
        if t in image_ids:
            if not out or out[-1] != -1:
                out.append(-1)
        else:
            out.append(t)
    return out


def image_ids_of(llm):
    tok = llm.get_tokenizer()
    return tuple(tok.convert_tokens_to_ids(t) for t in ("<|image_start|>", "<|patch|>", "<|image_end|>"))


def collapse_expanded(ids, image_ids):
    """Each expanded image (<|image_start|> <|patch|>*N <|image_end|>) back to the template's one <|patch|>."""
    start, patch, end = image_ids
    out, i = [], 0
    while i < len(ids):
        if ids[i] == start and i + 1 < len(ids) and ids[i + 1] == patch:
            j = i + 1
            while j < len(ids) and ids[j] == patch:
                j += 1
            if j < len(ids) and ids[j] == end:
                out.append(patch)
                i = j + 1
                continue
        out.append(ids[i])
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixtures", required=True, help="directory written by muse_fixtures.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="fixture names (default: all, shortest first)")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--max-model-len", type=int, default=100352)
    ap.add_argument("--max-batched", type=int, default=4096, help="max_num_batched_tokens (prefill chunk)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--dflash", help="DFlash2 drafter directory: generate with it, record acceptance")
    ap.add_argument("--spec-tokens", type=int, default=15)
    ap.add_argument("--sampled", action="store_true", help="with --dflash: sample at the model's recommended "
                    "settings (temperature 1, top_p 0.95, top_k 64, seed 0) instead of greedy")
    ap.add_argument("--no-teacher", action="store_true", help="skip the teacher-forced pass")
    ap.add_argument("--sequence-from", help="teacher-force each fixture's sequence.json from this run directory "
                    "instead of this run's own greedy completion (for the run-to-run floor)")
    ap.add_argument("--teacher-only", action="store_true", help="with --sequence-from: no generation, only the "
                    "teacher-forced pass (e.g. a variant of the package scored on the oracle's sequences)")
    ap.add_argument("--repeats", type=int, default=1, help="teacher-forced passes per fixture in this process")
    ap.add_argument("--dump", nargs="*", default=[], help="fixtures whose layer streams to save (teacher pass)")
    ap.add_argument("--load-only", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    fx_root, out_root = pathlib.Path(args.fixtures), pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    names = args.only or [p.name for p in fx_root.iterdir() if (p / "request.json").exists()]
    names = [n for n in names if n not in args.skip]
    plen = {n: len(json.loads((fx_root / n / "prompt.json").read_text())["prompt_ids"]) for n in names}
    names.sort(key=lambda n: plen[n])
    suffix = ("-dflash" + ("-sampled" if args.sampled else "")) if args.dflash else ""
    last = f"{STEM}.bin" if args.repeats == 1 else f"{STEM}-rep{args.repeats - 1}.bin"
    if args.teacher_only and not args.sequence_from:
        raise SystemExit("--teacher-only needs --sequence-from")
    todo = [n for n in names if (not args.teacher_only and not (out_root / n / f"chat{suffix}.json").exists())
            or (not args.no_teacher and not args.dflash and not (out_root / n / last).exists())
            or (n in args.dump and not (out_root / n / "streams").exists())]
    log(f"{len(todo)} of {len(names)} fixtures to do: {todo}")
    if not todo and not args.load_only:
        return

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM

    kw = dict(model=args.model, enforce_eager=True, max_model_len=args.max_model_len,
              max_num_batched_tokens=args.max_batched, max_num_seqs=1, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=False, max_logprobs=TOP_K, kv_cache_dtype="auto",
              limit_mm_per_prompt={"image": 4, "video": 0}, seed=0)
    if args.dflash:
        kw["speculative_config"] = {"method": "dflash", "model": args.dflash,
                                    "num_speculative_tokens": args.spec_tokens}
        kw["disable_log_stats"] = False
    llm = LLM(**kw)
    t_load = time.time() - t_start
    log(f"model loaded in {t_load:.1f}s")
    import torch
    import vllm
    env = {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
           "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0))}
    try:
        import flashinfer
        env["flashinfer"] = flashinfer.__version__
    except ImportError:
        pass
    def probe(model):
        h = torch.zeros(1, getattr(model.config, "text_config", model.config).hidden_size, dtype=torch.bfloat16,
                        device=next(model.parameters()).device)
        h[0, 0] = 1.0
        return str(model.compute_logits(h).dtype)
    try:
        env["logits_dtype"] = llm.apply_model(probe)[0]
    except Exception as e:  # noqa: BLE001 - informational only
        env["logits_dtype"] = repr(e)
    (out_root / f"load{suffix}.json").write_text(json.dumps({"load_seconds": round(t_load, 1), "engine": kw,
                                                            "versions": env}, indent=1) + "\n")
    if args.load_only:
        return
    dumper = StreamDumper(llm) if args.dump else None
    args.vcap = VisionCapture(llm) if not args.dflash else None
    tok = llm.get_tokenizer()
    image_ids = {tok.convert_tokens_to_ids(t) for t in ("<|patch|>", "<|image|>", "<|image_start|>", "<|image_end|>",
                                                        "<|tile_x_separator|>", "<|tile_y_separator|>")}
    image_ids.discard(None)
    image_ids.discard(tok.unk_token_id)

    gc = json.loads((pathlib.Path(args.model) / "generation_config.json").read_text())
    eos = gc.get("eos_token_id")
    args.stop_ids = sorted({eos} if isinstance(eos, int) else set(eos or []))
    log(f"stop ids {args.stop_ids}")
    failed = []
    for n in todo:
        try:
            run_fixture(n, args, llm, dumper, fx_root, out_root, suffix, image_ids)
        except Exception:  # one fixture failing must not end the run
            failed.append(n)
            log(f"{n}: FAILED\n{traceback.format_exc()}")
    log(f"failed: {failed}" if failed else "all fixtures done")
    log(f"total {time.time() - t_start:.1f}s")


def run_fixture(n, args, llm, dumper, fx_root, out_root, suffix, image_ids):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    fx, od = fx_root / n, out_root / n
    od.mkdir(parents=True, exist_ok=True)
    req, msgs = load_messages(fx)
    fixture = json.loads((fx / "prompt.json").read_text())
    want_ids = fixture["prompt_ids"]
    imgs = image_list(req, fx)
    chat_path = od / f"chat{suffix}.json"
    if not chat_path.exists() and not args.teacher_only:
        sample = dict(temperature=1.0, top_p=0.95, top_k=64, seed=0) if args.sampled else dict(temperature=0.0)
        # The generation config's stop ids given explicitly: vLLM adds them to stop_token_ids after the request's
        # stop set was built, which only a process boundary (re-serialization) refreshes, so an in-process engine
        # would not stop at <|eot|>.
        sp = SamplingParams(max_tokens=req.get("max_tokens", 256), logprobs=None if args.dflash else GEN_TOP,
                            skip_special_tokens=False, stop_token_ids=args.stop_ids, **sample)
        if imgs and args.vcap:
            args.vcap.set(True)
        m0 = llm.get_metrics() if args.dflash else None
        t0 = time.time()
        if fixture.get("assistant_prefix_ids"):
            prompt = TokensPrompt(prompt_token_ids=want_ids)
            if imgs:
                prompt["multi_modal_data"] = {"image": imgs}
            out = llm.generate([prompt], sp, use_tqdm=False)[0]
        else:
            out = llm.chat(msgs, sp, use_tqdm=False, tools=req.get("tools"), chat_template_kwargs=chat_kwargs(req))[0]
        secs = time.time() - t0
        c = out.outputs[0]
        if imgs and args.vcap:
            args.vcap.set(False)
            save_images(n, req, args.vcap.take(), out_root, od)
        gen = []
        for tid, d in zip(c.token_ids, c.logprobs or []):
            top = sorted(((t, lp.logprob) for t, lp in d.items() if lp.rank is not None and lp.rank <= GEN_TOP),
                         key=lambda x: -x[1])
            gen.append({"id": tid, "logprob": d[tid].logprob, "top": [[t, v] for t, v in top]})
        got = list(out.prompt_token_ids)
        match = got == want_ids if not imgs else collapse_images(got, image_ids) == collapse_images(want_ids, image_ids)
        rec = {"fixture": n, "prompt_ids": got, "prompt_matches_fixture": match,
               "completion_ids": list(c.token_ids), "text": c.text, "finish_reason": c.finish_reason,
               "stop_reason": c.stop_reason, "seconds": round(secs, 2), "generated": gen}
        if args.dflash:
            rec["spec_metrics"] = metrics_delta(m0, llm.get_metrics())
        chat_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n")
        log(f"{n}: prompt {len(got)} (matches fixture: {match}), {len(c.token_ids)} generated in {secs:.1f}s, "
            f"{c.finish_reason}: {c.text[:160]!r}")
    if args.dflash or args.no_teacher:
        return
    if args.sequence_from:
        seq = json.loads((pathlib.Path(args.sequence_from) / n / "sequence.json").read_text())
        tokens, prompt_len = seq["tokens"], seq["prompt_len"]
    else:
        rec = json.loads(chat_path.read_text())
        tokens = rec["prompt_ids"] + rec["completion_ids"]
        prompt_len = len(rec["prompt_ids"])
    (od / "sequence.json").write_text(json.dumps({"prompt_len": prompt_len, "tokens": tokens}) + "\n")

    def teacher(stem, meta, dump=False):
        prompt = TokensPrompt(prompt_token_ids=tokens)
        if imgs:
            # vLLM expands every <|patch|> of a token prompt, so it gets one placeholder per image.
            prompt = TokensPrompt(prompt_token_ids=collapse_expanded(tokens, image_ids_of(llm)),
                                  multi_modal_data={"image": imgs})
        if dump:
            dumper.set(True)
        t0 = time.time()
        try:
            o = llm.generate([prompt], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=TOP_K),
                             use_tqdm=False)[0]
        finally:
            if dump:
                dumper.set(False)
        secs = time.time() - t0
        if dump:
            log(f"{n}: saved streams of {dumper.save(od / 'streams', len(tokens))} layers")
        if list(o.prompt_token_ids) != tokens:
            raise RuntimeError(f"{n}: the teacher-forced prompt was changed by the renderer "
                               f"({len(o.prompt_token_ids)} vs {len(tokens)} ids)")
        write_dist(od / stem, tokens, o.prompt_logprobs, prompt_len, dict(meta, seconds=round(secs, 2)))
        log(f"{n}: teacher-forced {len(tokens)} tokens in {secs:.1f}s -> {stem}")

    need_dump = n in args.dump and not (od / "streams").exists()
    if not (od / f"{STEM}.bin").exists() or need_dump:
        teacher(STEM, {"engine": "vllm"}, dump=need_dump)
    for r in range(1, args.repeats):
        if not (od / f"{STEM}-rep{r}.bin").exists():
            teacher(f"{STEM}-rep{r}", {"engine": "vllm", "repeat": r})


if __name__ == "__main__":
    main()
