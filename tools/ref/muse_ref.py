#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B reference: an independent PyTorch implementation of the text model from its semantics (the
checkpoint's config.json, qat_quantization_spec.json and the safetensors), scoring token sequences teacher-forced.
Runs on the GPU (`--device cuda`, packed weights resident, each layer dequantized when it runs) or the CPU (each layer
read from disk when it runs).

The model (52 layers, D 6656, 32 query / 2 KV heads of 128, FF 19,968, vocabulary 202,048):
- Embedding: the token's row, then a weightless RMSNorm (eps 1e-5); no sqrt(D) scaling. Image rows (the <|patch|>
  tokens) come from the fixture (vLLM's projected rows, already normed): this reference covers the text path.
- Layer i: a = norm_in(h) (eps 1e-5); q, k, v, g = a @ {q,k,v,gate}_proj^T; q and k per head through a weightless
  RMSNorm (eps 1e-5), q times qk_scale_factor 3.87; sliding layers (rope theta != 0; 3 of every 4) rotate q and k
  NeoX style (pairs j, j+64; inv_freq = theta^(-2j/128); positions from 0) and attend to the query and the 2,047
  positions before it; global layers (3, 7, ..., 51) have no RoPE and full causal attention. Scores q.k / sqrt(128),
  softmax, times v (GQA 16:1); o = attention * sigmoid(g); h += norm_post_attn(o @ o_proj^T) (eps 1e-8);
  m = norm_pre_ffn(h) (eps 1e-5); h += norm_post_ffn(down(silu(gate(m)) * up(m))) (eps 1e-8). The four layer norms
  scale by (1 + w).
- Final: norm(h) * w (plain weight, eps 1e-5); logits z = lm_head(hN); 20 tanh(0.196116 z / 20) (output_multiplier,
  final_logit_softcapping).
- NVFP4 weights: byte j of a row holds element 2j in its low nibble and 2j+1 in its high nibble (bit 3 sign, bits 0-2
  index E2M1 {0, .5, 1, 1.5, 2, 3, 4, 6}); W = e2m1 * e4m3(weight_scale[16-block]) * weight_scale_2, exact in FP32.

Modes (`--mode`):
- B: the NVFP4 weights dequantized exactly, FP32 compute everywhere (`--dtype fp64` for the noise floor of B itself),
  no activation quantization, unquantized KV.
- B-static: B with the MLP inputs (gate/up input, down input) quantized the way vLLM serves the package: global
  g = 1 / input_scale (the layer's calibrated static scale); per 16 elements block scale sb = E4M3_RTNE(min(g amax / 6,
  448)); values E2M1_RTNE(clamp(x g / sb, -6, 6)) times sb / g; a block whose scale rounds to 0 is 0.
- B-dyn: the trained rule: per token row g = 2688 / max(row amax, 1e-12), the same block rule.
- C (information): the BF16 masters of the release (`--bf16-model`) for every text linear, FP32 compute, no
  activation quantization: what the quantization-aware-trained package costs.
Ablations (`--ablate`, for checking that the reference is sensitive to its semantics): final-norm-1pw (final norm
scaled by 1 + w), no-embed-norm, rope-interleaved (adjacent pairs instead of NeoX halves), rope-global (RoPE on the
global layers too), no-qk-scale (q not times 3.87).

Outputs the oracle.distributions/1 format of mistral5_compare.py for every position of the sequence: per position the
full-vocabulary log-sum-exp of the (soft-capped) logits, the target token's logit, and the top-k ids and logits.
Reads <fixture>/sequence.json ({prompt_len, tokens}, as muse_oracle.py writes it) and, for image fixtures,
<fixture>/image-N-embeds.npy.

    python -I tools/ref/muse_ref.py --model $M --fixture out/muse/oracle/vllm/code --out out/muse/ref/B --mode B
    python -I tools/ref/muse_ref.py --model $M --fixture out/muse/oracle/vllm/code --generate 64   # greedy sanity
"""
import argparse
import json
import math
import pathlib
import resource
import struct
import time

import numpy as np
import torch

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
          "F8_E4M3": torch.float8_e4m3fn, "I32": torch.int32, "I64": torch.int64}
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
# Byte -> (low nibble, high nibble): element 2j of a row is the low nibble of byte j.
NVFP4_LUT = torch.tensor([[E2M1[b & 15], E2M1[b >> 4]] for b in range(256)], dtype=torch.float32)
FP8_MAX = 448.0
PATCH = 200092
TEXT = "model.language_model."


class Checkpoint:
    """Tensors of a safetensors checkpoint (model.safetensors.index.json), read with plain file reads."""

    def __init__(self, root: pathlib.Path):
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.tensors, self.files = {}, {}
        for shard in sorted(set(index["weight_map"].values())):
            path = root / shard
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, t in header.items():
                a, b = t["data_offsets"]
                self.tensors[name] = (path, 8 + n + a, b - a, t["dtype"], t["shape"])

    def has(self, name):
        return name in self.tensors

    def raw(self, name, rows=None):
        """The tensor, or only rows [a, b) of its first dimension."""
        path, off, nbytes, dtype, shape = self.tensors[name]
        if rows is not None:
            row_bytes = nbytes // shape[0]
            off, nbytes, shape = off + rows[0] * row_bytes, (rows[1] - rows[0]) * row_bytes, [rows[1] - rows[0]] + shape[1:]
        if path not in self.files:
            self.files[path] = open(path, "rb", buffering=0)
        f = self.files[path]
        buf = bytearray(nbytes)
        f.seek(off)
        view, got = memoryview(buf), 0
        while got < nbytes:
            r = f.readinto(view[got:])
            if not r:
                raise SystemExit(f"{path}: short read of {name}")
            got += r
        t = torch.frombuffer(buf, dtype=torch.uint8) if nbytes else torch.empty(0, dtype=torch.uint8)
        return t.view(DTYPES[dtype]).reshape(shape)


# ---------------------------------------------------------------------------------------------------------------
# Quantizers (exact, elementwise).

def e4m3(x):
    """Saturating RTNE cast to E4M3 (FP32 in and out)."""
    return x.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()


# |x| -> E2M1 magnitude with ties to the even code: midpoints 0.25, 1.25, 2.5, 5 go down, 0.75, 1.75, 3.5 go up.
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_TIES_UP = torch.tensor([0.75, 1.75, 3.5])


def e2m1(x):
    """RTNE to E2M1 for |x| <= 6 (callers clamp), same dtype."""
    a = x.abs()
    b = E2M1_BOUNDS.to(a.device, a.dtype)
    idx = torch.bucketize(a, b)  # bounds[i-1] < a <= bounds[i] -> i: an exact midpoint goes down
    idx = idx + torch.isin(a, E2M1_TIES_UP.to(a.device, a.dtype)).long()
    return torch.copysign(E2M1_VALUES.to(a.device, a.dtype)[idx], x)


def nvfp4_act(x, g):
    """NVFP4 quantize-dequantize of activations [M, K] with the outer multiplier g (a scalar or [M, 1]): per 16
    elements sb = E4M3_RTNE(min(g amax / 6, 448)); q = E2M1_RTNE(clamp(x g / sb, +-6)); returns q sb / g."""
    M, K = x.shape
    xb = x.reshape(M, K // 16, 16)
    g = g.reshape(-1, 1, 1) if torch.is_tensor(g) and g.numel() > 1 else g
    amax = xb.abs().amax(-1, keepdim=True)
    sb = e4m3(torch.clamp(g * amax / 6.0, max=FP8_MAX)).to(x.dtype)
    step = sb / g  # the dequantized value of code 1.0 in this block
    q = e2m1(torch.clamp(torch.where(step > 0, xb / torch.where(step > 0, step, 1), 0), -6.0, 6.0))
    return (q * step).reshape(M, K)


def nvfp4_weight(codes, scales, scale2, dtype):
    """NVFP4 codes [N, K/2] U8, block scales [N, K/16] E4M3, global F32 -> W [N, K] (exact in FP32)."""
    N, half = codes.shape
    v = NVFP4_LUT.to(codes.device)[codes.long()].view(N, half * 2 // 16, 16)
    s = scales.float().view(N, -1, 1)
    return (v * s * scale2.float().reshape(())).view(N, half * 2).to(dtype)


# ---------------------------------------------------------------------------------------------------------------

class Reference:
    def __init__(self, ck, cfg, args, bf16=None):
        tc = cfg["text_config"]
        self.ck, self.bf16, self.args = ck, bf16, args
        self.dev = torch.device(args.device)
        self.dt = torch.float64 if args.dtype == "fp64" else torch.float32
        self.mode = args.mode
        self.ablate = set(args.ablate or [])
        self.D, self.L = tc["hidden_size"], tc["num_hidden_layers"]
        self.H, self.KV, self.hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        self.FF, self.V = tc["intermediate_size"], tc["vocab_size"]
        self.eps, self.post_eps = tc["rms_norm_eps"], tc["post_norm_eps"]
        self.qk_scale, self.window = tc["qk_scale_factor"], tc["sliding_window"]
        self.theta = tc["layer_rope_theta"]
        self.layer_types = tc["layer_types"]
        self.out_mult, self.cap = tc["output_multiplier"], tc["final_logit_softcapping"]
        self.layers = list(range(args.layers or self.L))
        self.cache = {}  # resident packed tensors (device runs)
        if self.dev.type == "cuda":
            t0 = time.time()
            for name in self.text_tensors():
                self.cache[name] = self.read(name).to(self.dev)
            print(f"resident weights loaded in {time.time() - t0:.1f}s, "
                  f"{sum(t.numel() * t.element_size() for t in self.cache.values()) / 2**30:.2f} GiB", flush=True)

    def text_tensors(self):
        names = []
        src = self.bf16 if self.mode == "C" else self.ck
        for name in src.tensors:
            if name.startswith(TEXT + "layers."):
                if int(name.split(".")[3]) in self.layers:
                    names.append(name)
            elif name.startswith(TEXT) or name.startswith("lm_head."):
                names.append(name)
        if self.mode == "C":  # the MLP input scales are read from the NVFP4 package only for B-static
            names = [n for n in names if not n.endswith("input_scale")]
        return names

    def read(self, name):
        src = self.bf16 if self.mode == "C" and self.bf16.has(name) else self.ck
        return src.raw(name)

    def t(self, name):
        return self.cache[name] if name in self.cache else self.read(name).to(self.dev)

    def weight(self, prefix):
        """The linear's weight [N, K] in the compute dtype: BF16 master (C) or dequantized NVFP4."""
        if self.mode == "C":
            return self.t(prefix + ".weight").to(self.dt)
        return nvfp4_weight(self.t(prefix + ".weight"), self.t(prefix + ".weight_scale"),
                            self.t(prefix + ".weight_scale_2"), self.dt)

    def norm(self, x, w=None, eps=1e-5, one_plus=True):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        if w is None:
            return y
        w = w.to(self.dt)
        return y * (1.0 + w) if one_plus else y * w

    def act_quant(self, x, prefix):
        if self.mode == "B-static":
            s = self.ck.raw(prefix + ".input_scale").to(self.dev).double().item()
            return nvfp4_act(x, 1.0 / s)
        if self.mode == "B-dyn":
            amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            return nvfp4_act(x, 2688.0 / amax)
        return x

    # --- embedding and head ---
    def embed(self, toks, image_rows=None):
        name = TEXT + "embed_tokens"
        idx = toks.to(self.dev)
        if self.mode == "C":
            e = self.t(name + ".weight")[idx].to(self.dt)
        else:
            e = nvfp4_weight(self.t(name + ".weight")[idx], self.t(name + ".weight_scale")[idx],
                             self.t(name + ".weight_scale_2"), self.dt)
        h = e if "no-embed-norm" in self.ablate else self.norm(e, eps=self.eps)
        if image_rows is not None:
            pos = (toks == PATCH).nonzero().flatten()
            if len(pos) != len(image_rows):
                raise SystemExit(f"{len(pos)} <|patch|> tokens but {len(image_rows)} image rows")
            h[pos.to(h.device)] = image_rows.to(self.dev, self.dt)
        return h

    def head_scores(self, hN, toks, top_k, chunk=2048):
        """Per position p < P: lse, the logit of toks[p + 1], top-k ids and logits (soft-capped)."""
        W = self.weight("lm_head")
        P = hN.shape[0]
        lse, tgt, ids, vals = [], [], [], []
        for a in range(0, P, chunk):
            z = hN[a:a + chunk] @ W.T
            z = self.cap * torch.tanh(z * self.out_mult / self.cap)
            lse.append(torch.logsumexp(z, -1).cpu())
            nxt = toks[a + 1:a + 1 + z.shape[0]].to(z.device)
            tg = torch.full((z.shape[0],), float("nan"), dtype=z.dtype, device=z.device)
            k = len(nxt)
            tg[:k] = z[torch.arange(k, device=z.device), nxt]
            tgt.append(tg.cpu())
            v, i = z.topk(top_k, -1)
            ids.append(i.cpu())
            vals.append(v.cpu())
        return torch.cat(lse), torch.cat(tgt), torch.cat(ids).int(), torch.cat(vals)

    # --- attention ---
    def rope(self, x, pos, theta):
        """x [T, heads, 128] rotated at positions pos [T] (angles in FP64)."""
        half = self.hd // 2
        inv = theta ** (-torch.arange(0, half, dtype=torch.float64, device=self.dev) * 2.0 / self.hd)
        ang = pos.to(self.dev, torch.float64)[:, None] * inv[None, :]
        cos, sin = ang.cos().to(x.dtype)[:, None, :], ang.sin().to(x.dtype)[:, None, :]
        if "rope-interleaved" in self.ablate:
            x1, x2 = x[..., 0::2], x[..., 1::2]
            out = torch.empty_like(x)
            out[..., 0::2], out[..., 1::2] = x1 * cos - x2 * sin, x2 * cos + x1 * sin
            return out
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    def attend(self, q, K, V, q_pos, window):
        """q [T, H, hd] at absolute positions q_pos; K, V [S, KV, hd] for positions 0..S-1."""
        T = q.shape[0]
        out = torch.empty_like(q)
        rep = self.H // self.KV
        scale = 1.0 / math.sqrt(self.hd)
        chunk = self.args.chunk
        for a in range(0, T, chunk):
            qp = q_pos[a:a + chunk]
            lo = max(0, int(qp[0]) - window + 1) if window else 0
            hi = int(qp[-1]) + 1
            k, v = K[lo:hi], V[lo:hi]
            qc = q[a:a + chunk].view(-1, self.KV, rep, self.hd)  # [c, KV, rep, hd]
            s = torch.einsum("cgrd,sgd->grcs", qc, k) * scale  # [KV, rep, c, s]
            kpos = torch.arange(lo, hi, device=self.dev)
            mask = kpos[None, :] > qp[:, None]
            if window:
                mask |= kpos[None, :] <= qp[:, None] - window
            s = s.masked_fill(mask, float("-inf"))
            p = torch.softmax(s, -1)
            o = torch.einsum("grcs,sgd->cgrd", p, v)
            out[a:a + chunk] = o.reshape(-1, self.H, self.hd)
        return out

    # --- layer ---
    def layer(self, i, h, pos, cache=None):
        """h [T, D] at positions pos; cache: dict of past K, V (absolute positions 0..) for incremental runs."""
        p = f"{TEXT}layers.{i}."
        T = h.shape[0]
        a = self.norm(h, self.t(p + "input_layernorm.weight"), self.eps)
        q = (a @ self.weight(p + "self_attn.q_proj").T).view(T, self.H, self.hd)
        k = (a @ self.weight(p + "self_attn.k_proj").T).view(T, self.KV, self.hd)
        v = (a @ self.weight(p + "self_attn.v_proj").T).view(T, self.KV, self.hd)
        g = a @ self.weight(p + "self_attn.gate_proj").T
        q = self.norm(q, eps=self.eps) * (1.0 if "no-qk-scale" in self.ablate else self.qk_scale)
        k = self.norm(k, eps=self.eps)
        sliding = self.layer_types[i] == "sliding_attention"
        theta = self.theta[i] or (500000.0 if "rope-global" in self.ablate else 0)
        if theta:
            q, k = self.rope(q, pos, theta), self.rope(k, pos, theta)
        if cache is not None:
            K = torch.cat([cache[i][0], k]) if i in cache else k
            V = torch.cat([cache[i][1], v]) if i in cache else v
            cache[i] = (K, V)
        else:
            K, V = k, v
        o = self.attend(q, K, V, pos.to(self.dev), self.window if sliding else 0).reshape(T, -1)
        o = o * torch.sigmoid(g)
        o = o @ self.weight(p + "self_attn.o_proj").T
        h = h + self.norm(o, self.t(p + "post_attention_layernorm.weight"), self.post_eps)
        m = self.norm(h, self.t(p + "pre_feedforward_layernorm.weight"), self.eps)
        Wg, Wu = self.weight(p + "mlp.gate_proj"), self.weight(p + "mlp.up_proj")
        Wd = self.weight(p + "mlp.down_proj")
        f = torch.empty_like(h)
        rows = self.args.mlp_rows
        for r in range(0, T, rows):
            x = self.act_quant(m[r:r + rows], p + "mlp.gate_proj")
            u = torch.nn.functional.silu(x @ Wg.T) * (x @ Wu.T)
            f[r:r + rows] = self.act_quant(u, p + "mlp.down_proj") @ Wd.T
        del Wg, Wu, Wd
        return h + self.norm(f, self.t(p + "post_feedforward_layernorm.weight"), self.post_eps)

    def forward(self, toks, image_rows=None, start=0, cache=None, dump=None):
        """The final normed hidden states [T, D] of toks at positions start.."""
        pos = torch.arange(start, start + len(toks))
        h = self.embed(toks.to(self.dev), image_rows)
        for i in self.layers:
            h = self.layer(i, h, pos, cache)
            if dump is not None:
                dump(i, h)
        one_plus = "final-norm-1pw" in self.ablate
        return self.norm(h, self.t(TEXT + "norm.weight"), self.eps, one_plus=one_plus)

    def generate(self, toks, n, image_rows=None, stop=(200001, 200008)):
        cache = {}
        hN = self.forward(toks, image_rows, 0, cache)
        out = []
        W = self.weight("lm_head")
        x = hN[-1:]
        for _ in range(n):
            z = x @ W.T
            nxt = int(z.argmax(-1))
            out.append(nxt)
            if nxt in stop:
                break
            x = self.forward(torch.tensor([nxt]), None, len(toks) + len(out) - 1, cache)
        return out


def write_dist(path, lse, target, ids, vals, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".bin"), "wb") as fh:
        fh.write(lse.float().numpy().tobytes())
        fh.write(target.float().numpy().tobytes())
        fh.write(ids.numpy().astype("<i4").tobytes())
        fh.write(vals.float().numpy().tobytes())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


def load_images(f):
    files = sorted(f.glob("image-*-embeds.npy"), key=lambda p: int(p.name.split("-")[1]))
    return torch.cat([torch.from_numpy(np.load(p)) for p in files]) if files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the NVFP4 package directory")
    ap.add_argument("--bf16-model", help="the BF16 release directory (mode C)")
    ap.add_argument("--fixture", nargs="+", required=True, help="directories with sequence.json (muse_oracle.py's)")
    ap.add_argument("--out", help="output directory: <fixture><suffix>.{bin,json}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--mode", choices=("B", "B-static", "B-dyn", "C"), default="B")
    ap.add_argument("--dtype", choices=("fp32", "fp64"), default="fp32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N tokens")
    ap.add_argument("--layers", type=int, default=0, help="run only the first N layers (debugging)")
    ap.add_argument("--chunk", type=int, default=256, help="query rows per attention chunk")
    ap.add_argument("--mlp-rows", type=int, default=4096, help="rows per MLP chunk")
    ap.add_argument("--ablate", nargs="*", choices=("final-norm-1pw", "no-embed-norm", "rope-interleaved",
                                                    "rope-global", "no-qk-scale"))
    ap.add_argument("--generate", type=int, default=0, help="greedy-generate this many tokens after the fixture's "
                    "prompt and print them (needs transformers for the text)")
    ap.add_argument("--dump-dir", help="save the stream after every layer to <dir>/<fixture>/streams-NN.npy")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    root = pathlib.Path(args.model)
    cfg = json.loads((root / "config.json").read_text())
    ck = Checkpoint(root)
    bf16 = Checkpoint(pathlib.Path(args.bf16_model)) if args.mode == "C" else None
    if args.mode == "C" and bf16 is None:
        raise SystemExit("mode C needs --bf16-model")
    ref = Reference(ck, cfg, args, bf16)
    t_all = time.time()
    with torch.no_grad():
        for f in args.fixture:
            f = pathlib.Path(f)
            seq = json.loads((f / "sequence.json").read_text())
            toks = torch.tensor(seq["tokens"], dtype=torch.long)
            prompt_len = seq["prompt_len"]
            images = load_images(f)
            t0 = time.time()
            if args.generate:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(args.model)
                out = ref.generate(toks[:prompt_len], args.generate, images)
                vllm = seq["tokens"][prompt_len:prompt_len + len(out)]
                same = next((i for i, (x, y) in enumerate(zip(out, vllm)) if x != y), len(out))
                print(f"{f.name}: mode {args.mode}, {len(out)} greedy tokens in {time.time() - t0:.1f}s, the same as "
                      f"the sequence's first {same}:\n{tok.decode(out, skip_special_tokens=False)!r}", flush=True)
                continue
            if args.limit:
                toks = toks[:args.limit]
            dump = None
            if args.dump_dir:
                d = pathlib.Path(args.dump_dir) / f.name
                d.mkdir(parents=True, exist_ok=True)
                dump = lambda i, h, d=d: np.save(d / f"streams-{i:02d}.npy", h.float().cpu().numpy())  # noqa: E731
            hN = ref.forward(toks, images, dump=dump)
            P = len(toks) - 1
            lse, target, ids, vals = ref.head_scores(hN[:P], toks, args.top_k)
            meta = {"engine": "quench6k-muse-ref", "format": "oracle.distributions/1", "mode": "teacher_forced",
                    "positions": P, "prompt_len": prompt_len, "top_k": args.top_k, "precision": args.mode,
                    "dtype": args.dtype, "ablate": sorted(ref.ablate), "layers": len(ref.layers),
                    "device": args.device, "image_rows": "vllm" if images is not None else None,
                    "seconds": round(time.time() - t0, 1)}
            write_dist(pathlib.Path(args.out) / f"{f.name}{args.suffix}", lse, target, ids, vals, meta)
            nll = (lse - target)
            comp = nll[prompt_len - 1:].mean().item()
            print(f"{f.name}: {P} positions, mode {args.mode}, completion NLL {comp:.4f} (PPL {math.exp(comp):.3f}), "
                  f"all NLL {nll.mean().item():.4f}, {time.time() - t0:.1f}s", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    print(f"total {time.time() - t_all:.1f}s, peak RSS {rss:.1f} GiB, peak GPU {gpu:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
