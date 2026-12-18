#!/usr/bin/env python3
"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) reference: an independent PyTorch implementation of the model
from its semantics (the consolidated checkpoint's params.json, the safetensors and the published vLLM fork's
documented behaviour), scoring token sequences teacher-forced while streaming one block of weights at a time.
CPU by default (`--device cuda` for speed). Covers the text trunk, the 3-step MTP head and the Pixtral vision path.

The model (72 sublayers in 40 blocks of one mixer and at most one FFN, three residual streams):
- Streams S = [T, 3, D], each a copy of the token embedding at the start (image embeddings at [IMG] tokens).
- Wide residual read: mix = sum_i sigmoid(r_i) S_i, then RMSNorm with the read's weight. Write:
  S_i <- S_i (1 - 0.1 sigmoid(-q_i)) + 2 sigmoid(w_i) u. Readout at the end: norm(read(S)), FP32 logits.
- Block: a = attention_norm(read_att(S)); MoE blocks also u = shortcut_moe_pre_norm(read_shortcut(S)) from the
  same S (before the mixer writes). y = mixer(a); S <- write_att(S, y). With an FFN: f = ffn_norm(read_ffn(S));
  dense: S <- write_ffn(S, W2 act(W1 f)); MoE: S <- write_ffn(S, routed(u) + shared(f)).
- GDP (Gated DeltaProduct, `M`): BF16 projections q [24x128], k [24 heads x 3 Householder x 128] (head-major),
  v [24x3x64], gate z [24x64], decay [24], beta [24x3]; causal depthwise conv (width 4, no bias) + SiLU over
  [q|k|v]; g = -exp(A_log) softplus(decay + dt_bias); beta = sigmoid; per token, S <- exp(g) S once, then for each
  Householder j: S <- S + beta_j (v_j - S k_j) k_j^T with l2-normalized k_j (eps 1e-6); o = S q / sqrt(128) with
  l2-normalized q. State [64 x 128] per head in FP32 (`--scan fp64`). Then rmsnorm_64(o * silu(z)) * w, wo.
- DSA (`*`): single-KV-head sparse attention, head dim 256, 16 query heads, no positional encoding, scale 1/16,
  MXFP8 q/k/v/o; the lightning indexer (4 heads x 128, LayerNorm'd q and k, relu-weighted dot products) selects
  the top 2048 keys per query (all of them below 2048). Ties: higher score first, then lower index.
- MoE: sigmoid router (FP32) with a load-balancing bias added to the scores for the choice only, top 10, weights
  normalized and times 3.16; the routed experts work in a 768-wide latent (down_proj before, RMSNorm + up_proj
  after the weighted sum), MXFP4 (E2M1, E8M0 per 32), act(x) = relu(16 tanh(x / 16))^2, not gated; one shared
  MXFP8 expert of width 4096 on the FFN read.
- Dense FFN (`-`, 4 blocks): MXFP8 3072 -> 12288 -> 3072, same activation.
- MTP: x = mtp_linear([mtp_norm_e(E[t+1]); mtp_norm_h(h_t)]); a single-stream block with DSA attention (own
  indexer, BF16 KV) and a shortcut MoE whose routed input is shortcut_norm(x); out = mtp_norm(x + attn + ffn), the
  next step's h; logits from the shared head.
- Vision: Pixtral (30 layers, 2048 wide, 16 heads, 2D RoPE theta 1e4, SwiGLU 6144, RMSNorm eps 1e-5), then
  pre_mm_projector_norm, 2x2 patch merger, adapter w_out(gelu_tanh(w_in x)); the embeddings replace the [IMG]
  tokens' rows ([IMG_BREAK] and [IMG_END] keep their text embeddings).

Precision modes:
- `--mode A` (as served, the trained function): the "FP8" linears' BF16 masters quantized at load to E4M3 with the
  checkpoint's power-of-two scale per 1x32 block; dynamic MXFP8 activations (power-of-two scale per 32, rounded
  up, RTNE E4M3) into every MXFP8 linear and both routed-expert GEMMs (W4A8); BF16 activations between ops; BF16
  streams written with FP32 FMAs; FP8 KV cache (per-128 power-of-two scales) and FP8 indexer q/k.
- `--mode B` (precise): the same MXFP8/MXFP4 weights; activations unquantized and FP32 everywhere (streams, KV,
  indexer scores); the noise floor next to A is |A - B|.
- `--mode C` (information): like B with the BF16 masters for the MXFP8 linears.

Outputs the oracle.distributions/1 format (see oracle/README.md) for every position of the sequence, optionally
the MTP head's teacher-forced distributions (`--mtp`), per-block stream dumps (`--dump-blocks`) and, with
`--prompt-ids`, the next-token candidates of a prompt.

    python -I tools/ref/mistral5_ref.py --model $M --fixture out/mistral5/fixtures/code --out out/mistral5/ref --mode A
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
import torch.nn.functional as F

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
          "F8_E4M3": torch.float8_e4m3fn, "I32": torch.int32, "I64": torch.int64}
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
# Byte -> (low nibble, high nibble): element 2i of a row is the low nibble of byte i.
MXFP4_LUT = torch.tensor([[E2M1[b & 15], E2M1[b >> 4]] for b in range(256)], dtype=torch.float32)
FP8_MAX = 448.0
IMG, IMG_BREAK, IMG_END = 10, 12, 13


class Checkpoint:
    """Tensors read with plain file reads (no mmap: the process's RSS is what it holds)."""

    def __init__(self, root: pathlib.Path):
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.tensors, self.files = {}, {}
        for shard in sorted(set(index["weight_map"].values())):
            path = root / shard
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            end = max(t["data_offsets"][1] for t in header.values())
            if path.stat().st_size != 8 + n + end:
                raise SystemExit(f"{path}: {path.stat().st_size} bytes, the header says {8 + n + end}")
            for name, t in header.items():
                a, b = t["data_offsets"]
                self.tensors[name] = (path, 8 + n + a, b - a, t["dtype"], t["shape"])
        missing = set(index["weight_map"]) - set(self.tensors)
        if missing:
            raise SystemExit(f"{len(missing)} tensors of the index are in no shard, e.g. {sorted(missing)[0]}")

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
# Quantizers (exact, elementwise; no fork code).

def pow2_ceil(x):
    """The smallest power of two >= x for x > 0 (0 for x == 0), via the FP32 bit pattern."""
    bits = x.float().contiguous().view(torch.int32)
    up = ((bits + 0x7FFFFF) & 0x7F800000)
    return torch.where(x > 0, up.view(torch.float32), torch.zeros_like(x, dtype=torch.float32))


def e4m3(x):
    """Saturating RTNE cast to E4M3, returned as FP32."""
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()


def mxfp8_act(x):
    """Dynamic MXFP8: per 32 consecutive elements of the last dim, scale = 2^ceil(log2(amax / 448)) (E8M0),
    values E4M3 RTNE. Returns the dequantized FP32 tensor."""
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    scale = pow2_ceil(xb.abs().amax(-1, keepdim=True) / FP8_MAX)
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    return (e4m3(xb * inv) * scale).reshape(shp)


def fp8_group(x, group):
    """E4M3 with one power-of-two scale (rounded up) per `group` elements of the last dim (KV cache, indexer)."""
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // group, group)
    scale = pow2_ceil(xb.abs().amax(-1, keepdim=True) / FP8_MAX)
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    return e4m3(xb * inv).reshape(shp), scale.reshape(*shp[:-1], shp[-1] // group)


def mxfp8_weight(w, scale):
    """A BF16 master [O, I] with its F32 power-of-two scales [O, I/32]: E4M3(w / s) * s in FP32."""
    O, I = w.shape
    wb = w.float().view(O, I // 32, 32)
    s = scale.float().view(O, I // 32, 1)
    return (e4m3(wb / s) * s).view(O, I)


def mxfp4_weight(codes, scales):
    """MXFP4 [O, I/2] U8 codes (even element in the low nibble) with E8M0 [O, I/32] scales -> FP32 [O, I]."""
    O, half = codes.shape
    v = MXFP4_LUT.to(codes.device)[codes.long()].view(O, half * 2 // 32, 32)
    s = torch.exp2(scales.float() - 127.0).view(O, -1, 1)
    return (v * s).view(O, half * 2)


def pattern_blocks(pattern):
    """[(mixer sublayer, mixer kind, ffn sublayer or None, ffn kind or None)] for a hybrid layer pattern."""
    blocks = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append([i, ch, None, None])
        elif ch in "-E":
            assert blocks and blocks[-1][2] is None, f"pattern {pattern!r}: {ch!r} at {i} has no mixer"
            blocks[-1][2], blocks[-1][3] = i, ch
        else:
            raise ValueError(f"pattern char {ch!r}")
    return [tuple(b) for b in blocks]


class Reference:
    def __init__(self, ck, params, args):
        self.ck, self.P = ck, params
        self.mode = args.mode
        self.dev = torch.device(args.device)
        self.scan_dt = {"fp32": torch.float32, "fp64": torch.float64}[args.scan]
        self.D = params["dim"]
        self.eps = params["norm_eps"]
        self.blocks = pattern_blocks(params["hybrid_layer_pattern"])
        if args.blocks:
            self.blocks = self.blocks[:args.blocks]
        g = params["gdp"]
        self.gH, self.gK, self.gV, self.gNH = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        self.gConv = g["conv_kernel_size"]
        self.nH, self.hd = params["n_heads"], params["head_dim"]
        dsa = params["dsa"]
        self.iH, self.iD, self.topk = dsa["n_heads"], dsa["head_dim"], dsa["topk"]
        self.ieps = dsa.get("norm_eps", 1e-6)
        moe = params["moe"]
        self.nE, self.kE, self.rscale = moe["num_experts"], moe["num_experts_per_tok"], moe["routed_scale"]
        self.clamp = params["squared_relu_tanh_clamp_scale"]
        wr = params["residual"]["wide_residual"]
        self.nS, self.max_forget = wr["num_residuals"], wr["retention"]["max_forget"]
        self.dump_blocks = set(args.dump_blocks or [])
        self.dump_dir = pathlib.Path(args.dump_dir) if args.dump_dir else None
        self.chunk = args.chunk
        self.ablate = set(args.ablate or [])

    # -- precision -----------------------------------------------------------------------------------------
    @property
    def A(self):
        return self.mode == "A"

    def r(self, x):
        """An op's output: rounded to BF16 in mode A, FP32 otherwise."""
        return x.to(torch.bfloat16).float() if self.A else x.float()

    def stream(self, x):
        return x.to(torch.bfloat16).float() if self.A else x.float()

    # -- weights -------------------------------------------------------------------------------------------
    def t(self, name):
        return self.ck.raw(name).to(self.dev)

    def p(self, name):
        return self.t(name).float()

    def w_bf16(self, name):
        """A BF16 linear's weight [O, I] as FP32."""
        return self.t(name + ".weight").float()

    def w_mx8(self, name):
        """An MXFP8 linear: BF16 master + qscale_weight. A/B: quantized as served; C: the master."""
        w = self.t(name + ".weight")
        if self.mode == "C":
            return w.float()
        return mxfp8_weight(w, self.t(name + ".qscale_weight"))

    # -- ops -----------------------------------------------------------------------------------------------
    def lin(self, x, w):
        """BF16-weight linear: FP32 accumulation, output rounded once (mode A)."""
        return self.r(F.linear(x.float(), w))

    def lin8(self, x, w):
        """MXFP8 linear: mode A quantizes the activation to MXFP8 first."""
        if self.A:
            x = mxfp8_act(x)
        return self.r(F.linear(x.float(), w))

    def rms(self, x, w, eps=None):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + (self.eps if eps is None else eps))
        return self.r(y * w)

    def layernorm(self, x, w, b, eps):
        xf = x.float()
        mu = xf.mean(-1, keepdim=True)
        var = (xf - mu).square().mean(-1, keepdim=True)
        return self.r((xf - mu) * torch.rsqrt(var + eps) * w + b)

    def act(self, x):
        """relu(c tanh(x / c))^2 in FP32, rounded once."""
        c = self.clamp
        return self.r(F.relu(c * torch.tanh(x.float() / c)).square())

    # -- wide residual ---------------------------------------------------------------------------------------
    def read(self, S, logit, norm_w):
        """norm(sum_i sigmoid(logit_i) S_i); mode A rounds the factors and the mix to BF16 as the fused kernel."""
        f = torch.sigmoid(logit.float())
        if self.A:
            f = f.to(torch.bfloat16).float()
        mix = sum(f[i] * S[:, i] for i in range(self.nS))
        if self.A:
            mix = mix.to(torch.bfloat16).float()
        return self.rms(mix, norm_w)

    def write(self, S, update, write_logit, ret_logit):
        w = 2 * torch.sigmoid(write_logit.float())
        ret = 1 - self.max_forget * torch.sigmoid(-ret_logit.float())
        out = S * ret.view(1, -1, 1) + update.float()[:, None, :] * w.view(1, -1, 1)
        return self.stream(out)

    # -- GDP -------------------------------------------------------------------------------------------------
    def gdp(self, a, pre):
        T = a.shape[0]
        H, K, V, NH = self.gH, self.gK, self.gV, self.gNH
        at = pre + "attention."
        wq, wk, wv, wz = (self.w_bf16(at + n) for n in ("wq", "wk", "wv", "wo_gate"))
        q_raw, k_raw, v_raw, z = (self.lin(a, w) for w in (wq, wk, wv, wz))
        del wq, wk, wv, wz
        decay = self.lin(a, self.w_bf16(at + "w_decay"))
        beta_logit = self.lin(a, self.w_bf16(at + "w_beta"))

        def conv(x, w):  # causal depthwise conv, weight [C, width]: tap width-1 is the current token, + SiLU
            Wd = w.shape[1]
            xp = F.pad(x.float().t()[None], (Wd - 1, 0))
            y = F.conv1d(xp, w.float()[:, None, :], groups=x.shape[1])[0].t()
            return self.r(F.silu(y))

        q = conv(q_raw, self.p(at + "q_conv1d.weight")).view(T, H, K)
        k = conv(k_raw, self.p(at + "k_conv1d.weight"))
        v = conv(v_raw, self.p(at + "v_conv1d.weight"))
        if "hh-major" in self.ablate:  # ablation: [Householder][head] instead of [head][Householder]
            k = k.view(T, NH, H, K).transpose(1, 2)
            v = v.view(T, NH, H, V).transpose(1, 2)
        k, v = k.reshape(T, H, NH, K), v.reshape(T, H, NH, V)
        del q_raw, k_raw, v_raw
        A_log, dt_bias = self.p(at + "decay.A_log"), self.p(at + "decay.dt_bias")
        g = -torch.exp(A_log) * F.softplus(decay.float() + dt_bias)  # [T, H]
        beta = torch.sigmoid(beta_logit.float())
        beta = beta.view(T, NH, H).transpose(1, 2) if "hh-major" in self.ablate else beta.view(T, H, NH)
        sd = self.scan_dt

        def l2n(x):
            x = x.to(sd)
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

        qn, kn = l2n(q), l2n(k)
        if self.A and "qk-fp32" not in self.ablate:
            # As served: the FLA kernels take the l2-normalized q and k in BF16.
            qn, kn = qn.to(torch.bfloat16).to(sd), kn.to(torch.bfloat16).to(sd)
        v, beta, g = v.to(sd), beta.to(sd), g.to(sd)
        state = torch.zeros(H, V, K, dtype=sd, device=a.device)
        out = torch.empty(T, H, V, dtype=sd, device=a.device)
        eg = torch.exp(g)
        scale = K ** -0.5
        order = list(range(NH))[::-1] if "beta-reverse" in self.ablate else list(range(NH))
        for t in range(T):
            state.mul_(eg[t].view(H, 1, 1))
            for jj, j in enumerate(order):
                if jj and "decay-all" in self.ablate:  # ablation: the decay before every substep
                    state.mul_(eg[t].view(H, 1, 1))
                kj = kn[t, :, j]                                    # [H, K]
                sk = torch.einsum("hvk,hk->hv", state, kj)          # [H, V]
                delta = beta[t, :, j, None] * (v[t, :, j] - sk)     # [H, V]
                state.add_(delta[:, :, None] * kj[:, None, :])
            out[t] = torch.einsum("hvk,hk->hv", state, qn[t]) * scale
        o = self.r(out.float())                                     # [T, H, V]
        zz = z.view(T, H, V)
        x = o * F.silu(zz)
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        y = self.r(y.reshape(T, H * V) * self.p(at + "o_norm.weight"))
        return self.lin(y, self.w_bf16(at + "wo"))

    # -- DSA ---------------------------------------------------------------------------------------------------
    def indexer_select(self, a, at):
        """[T, min(T, topk)] selected key indices per query (causal), -1 padded."""
        T = a.shape[0]
        ix = at + "indexer."
        qin = self.layernorm(a, self.p(ix + "q_input_norm.weight"), self.p(ix + "q_input_norm.bias"), self.ieps)
        qi = self.lin8(qin, self.w_mx8(ix + "wq_b")).view(T, self.iH, self.iD)
        ki = self.lin(a, self.w_bf16(ix + "wk"))
        wts = self.lin(a, self.w_bf16(ix + "weights_proj"))       # [T, iH]
        ki = self.layernorm(ki, self.p(ix + "k_norm.weight"), self.p(ix + "k_norm.bias"), self.ieps)
        c = self.iD ** -0.5 * self.iH ** -0.5
        if self.A:
            q8, qs = fp8_group(qi, self.iD)                          # [T, iH, iD], [T, iH]
            k8, ks = fp8_group(ki, self.iD)                          # [T, iD], [T, 1]
            weff = wts.float() * qs.view(T, self.iH) * c
            kk, ksc = k8, ks.view(-1)
        else:
            q8, weff, kk, ksc = qi.float(), wts.float() * c, ki.float(), None
        k_sel = min(T, self.topk)
        sel = torch.full((T, k_sel), -1, dtype=torch.long, device=a.device)
        if T <= self.topk:
            ar = torch.arange(T, device=a.device)
            sel[:] = torch.where(ar[None, :] <= ar[:, None], ar[None, :], -1)
            return sel
        sel[: self.topk] = torch.where(torch.arange(self.topk)[None, :] <= torch.arange(self.topk)[:, None],
                                       torch.arange(self.topk)[None, :], -1).to(a.device)
        for s0 in range(self.topk, T, 256):
            s1 = min(T, s0 + 256)
            dots = torch.einsum("thd,nd->thn", q8[s0:s1], kk[:s1])  # [c, iH, n]
            if ksc is not None:
                dots = dots * ksc[None, None, :s1]
            score = (F.relu(dots) * weff[s0:s1, :, None]).sum(1)  # [c, n]
            pos = torch.arange(s0, s1, device=a.device)
            score = score.masked_fill(torch.arange(s1, device=a.device)[None, :] > pos[:, None], -math.inf)
            # Higher score first, then the lower index: a stable sort of the negated scores.
            order = torch.sort(-score, dim=1, stable=True).indices[:, : self.topk]
            sel[s0:s1] = order
        return sel

    def dsa(self, a, at, kv_fp8):
        T = a.shape[0]
        q = self.lin8(a, self.w_mx8(at + "wq")).view(T, self.nH, self.hd)
        k = self.lin8(a, self.w_mx8(at + "wk"))
        v = self.lin8(a, self.w_mx8(at + "wv"))
        if self.A and kv_fp8:
            k8, ks = fp8_group(k, 128)
            v8, vs = fp8_group(v, 128)
            k = (k8.view(T, 2, 128) * ks[..., None]).view(T, 256)
            v = (v8.view(T, 2, 128) * vs[..., None]).view(T, 256)
        sel = self.indexer_select(a, at)
        scale = self.hd ** -0.5
        out = torch.empty(T, self.nH, self.hd, device=a.device)
        for s0 in range(0, T, self.chunk):
            s1 = min(T, s0 + self.chunk)
            idx = sel[s0:s1]                                          # [c, kk]
            valid = idx >= 0
            ii = idx.clamp_min(0)
            kg, vg = k[ii], v[ii]                                     # [c, kk, 256]
            lg = torch.einsum("chd,cnd->chn", q[s0:s1].float(), kg.float()) * scale
            lg = lg.masked_fill(~valid[:, None, :], -math.inf)
            pr = torch.softmax(lg, dim=-1)
            out[s0:s1] = torch.einsum("chn,cnd->chd", pr, vg.float())
        o = self.r(out.reshape(T, self.nH * self.hd))
        return self.lin8(o, self.w_mx8(at + "wo"))

    # -- FFNs ------------------------------------------------------------------------------------------------
    def dense(self, f, pre):
        h = self.act(self.lin8(f, self.w_mx8(pre + "w1")))
        return self.lin8(h, self.w_mx8(pre + "w2"))

    def moe(self, u, f, pre):
        """routed(u) and shared(f) for the MoE at `pre` (`layers.N.` or `mtp_layers.0.`)."""
        T = u.shape[0]
        logits = F.linear(u.float(), self.w_bf16(pre + "gate"))      # FP32 router
        s = torch.sigmoid(logits)
        keys = s + self.p(pre + "router_biases")
        # Top-k by key; on equal keys the lower expert index first (a stable descending sort).
        ids = torch.sort(-keys, dim=-1, stable=True).indices[:, : self.kE]
        wsel = s.gather(1, ids)
        wsel = wsel / wsel.sum(-1, keepdim=True) * self.rscale
        lat = self.lin(u, self.w_bf16(pre + "routed_expert_down_proj"))  # [T, 768]
        x_in = mxfp8_act(lat) if self.A and "moe-a16" not in self.ablate else lat.float()
        acc = torch.zeros(T, lat.shape[1], device=u.device)
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.nE).tolist()
        tok_of = order // self.kE
        pos = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            rows = order[pos:pos + n]
            toks = tok_of[pos:pos + n]
            pos += n
            ep = f"{pre}experts.{e}."
            w1 = mxfp4_weight(self.t(ep + "w1.weight"), self.t(ep + "w1.weight_scale"))
            w2 = mxfp4_weight(self.t(ep + "w2.weight"), self.t(ep + "w2.weight_scale"))
            h = F.linear(x_in[toks], w1)
            if self.A:  # as served (sm_120 Humming W4A8): the fc1 output is BF16 before the clamp
                h = h.to(torch.bfloat16).float()
            c = self.clamp
            h = F.relu(c * torch.tanh(h / c)).square()
            if self.A and "moe-a16" not in self.ablate:
                h = mxfp8_act(h)
            y = F.linear(h, w2)                                        # [n, 768] FP32
            wt = wsel.reshape(-1)[rows]
            acc.index_add_(0, toks, y * wt[:, None])
        routed = self.r(acc)
        routed = self.rms(routed, self.p(pre + "routed_expert_norm.weight"))
        routed = self.lin(routed, self.w_bf16(pre + "routed_expert_up_proj"))
        shared = self.dense(f, pre + "shared_experts.")
        return routed, shared, ids

    # -- blocks ----------------------------------------------------------------------------------------------
    def block(self, S, b):
        mi, mk, fi, fk = b
        pre = f"layers.{mi}."
        is_moe = fk == "E"
        a = self.read(S, self.p(pre + "attention_connection.reader.read_logit"), self.p(pre + "attention_norm.weight"))
        if is_moe and "shortcut-after" not in self.ablate:
            u = self.read(S, self.p(pre + "shortcut_moe_reader.read_logit"), self.p(pre + "shortcut_moe_pre_norm.weight"))
        y = self.gdp(a, pre) if mk == "M" else self.dsa(a, pre + "attention.", kv_fp8=self.P["dsa"]["fp8_kv_cache"])
        S = self.write(S, y, self.p(pre + "attention_connection.writer.write_logit"),
                       self.p(pre + "attention_connection.writer.discount.retention_logit"))
        if is_moe and "shortcut-after" in self.ablate:  # ablation: the shortcut read after the mixer's write
            u = self.read(S, self.p(pre + "shortcut_moe_reader.read_logit"), self.p(pre + "shortcut_moe_pre_norm.weight"))
        if fk is None:
            return S
        fpre = f"layers.{fi if fk == '-' else mi}."
        f = self.read(S, self.p(fpre + "ffn_connection.reader.read_logit"), self.p(fpre + "ffn_norm.weight"))
        if fk == "-":
            upd = self.dense(f, fpre + "ffn.ffn.")
        else:
            routed, shared, _ = self.moe(u, f, pre)
            upd = routed.float() + shared.float()                      # summed in FP32, not rounded
        return self.write(S, upd, self.p(fpre + "ffn_connection.writer.write_logit"),
                          self.p(fpre + "ffn_connection.writer.discount.retention_logit"))

    def embed(self, tokens, image_embeds=None):
        uniq, inv = torch.unique(tokens, return_inverse=True)
        rows = torch.stack([self.ck.raw("tok_embeddings.weight", (int(t), int(t) + 1))[0] for t in uniq.tolist()])
        e = rows.to(self.dev).float()[inv]
        if image_embeds is not None:
            mask = tokens == IMG
            assert int(mask.sum()) == image_embeds.shape[0], (int(mask.sum()), image_embeds.shape)
            e[mask] = image_embeds.float()
        return e

    def forward(self, tokens, image_embeds=None, tag="seq"):
        """Final normed hidden states [T, D] of one sequence."""
        x = self.embed(tokens, image_embeds)
        S = self.stream(x[:, None, :].repeat(1, self.nS, 1))
        for bi, b in enumerate(self.blocks):
            t0 = time.time()
            S = self.block(S, b)
            if bi in self.dump_blocks and self.dump_dir is not None:
                d = self.dump_dir / tag
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"streams-{bi:02d}.npy", S.float().cpu().numpy())
            print(f"  block {bi:2d} ({b[1]}{b[3] or ''}) {time.time() - t0:6.1f}s", flush=True)
        h = self.read(S, self.p("wide_residual_readout.read_logit"), self.p("norm.weight"))
        return h

    # -- MTP -------------------------------------------------------------------------------------------------
    def mtp(self, tokens, h, depth, img_emb=None):
        """Teacher-forced MTP hidden states: step 1 at position p reads (tok[p+1], h[p]) and predicts tok[p+2];
        step d > 1 reads (tok[p+d], the step d-1 output at p+d-2... ) as a chained draft does. Returns a list of
        [T - d, D] normed outputs, the step-d output at index p predicting tok[p + d + 1]. Image tokens take
        their image embeddings (as the fork's drafter: the token at p + 1 is embedded with the image rows)."""
        pre = "mtp_layers.0."
        E = self.embed(tokens, img_emb)
        lin_w = self.w_mx8("mtp_linear")
        outs, hin = [], h
        for d in range(1, depth + 1):
            n = len(tokens) - d
            if n <= 0:
                break
            e = self.rms(E[d:d + n], self.p("mtp_norm_e.weight"))
            hh = self.rms(hin[:n], self.p("mtp_norm_h.weight"))
            x = self.lin8(torch.cat([e, hh], dim=-1), lin_w)
            a = self.rms(x, self.p(pre + "attention_norm.weight"))
            attn = self.dsa(a, pre + "attention.", kv_fp8=self.P["mtp"]["dsa"].get("fp8_kv_cache", False))
            r2 = self.r(x + attn)
            f = self.rms(r2, self.p(pre + "ffn_norm.weight"))
            u = self.rms(x, self.p(pre + "shortcut_moe_pre_norm.weight"))
            routed, shared, _ = self.moe(u, f, pre)
            ffn = self.r(routed + shared)
            out = self.rms(ffn + r2, self.p("mtp_norm.weight"))
            outs.append(out)
            hin = out
        return outs

    # -- vision ----------------------------------------------------------------------------------------------
    def vision(self, images, taps=None):
        """Pixtral: preprocessed CHW images (multiples of 28 px) -> [sum of (H/28)(W/28), D] embeddings.
        With a dict `taps`, keeps the activations (vision-ln-pre, vision-layer-NN, vision-pre-norm,
        vision-merged) on the CPU."""
        def tap(name, t):
            if taps is not None:
                taps[name] = t.float().cpu()
        ve = self.P["vision_encoder"]
        Dv, nh, ps, L = ve["hidden_size"], ve["num_attention_heads"], ve["patch_size"], ve["num_hidden_layers"]
        hd = Dv // nh
        conv_w = self.p("vision_encoder.patch_conv.weight")              # [Dv, 3, 14, 14]
        feats, grids = [], []
        for im in images:
            im = im.to(self.dev).float()
            gh, gw = im.shape[1] // ps, im.shape[2] // ps
            patches = im.view(3, gh, ps, gw, ps).permute(1, 3, 0, 2, 4).reshape(gh * gw, 3 * ps * ps)
            feats.append(self.lin(self.r(patches), conv_w.view(Dv, -1)))
            grids.append((gh, gw))
        x = torch.cat(feats)
        x = self.rms(x, self.p("vision_encoder.ln_pre.weight"), 1e-5)
        tap("vision-ln-pre", x)
        # 2D RoPE: per head, 64 rotation pairs (interleaved elements 2i, 2i+1): the first 32 use the row index
        # with frequencies theta^(-4m/hd), the last 32 the column index with theta^(-(4m+2)/hd).
        base = 1.0 / (ve["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        pos = torch.cat([torch.stack(torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij"), -1).view(-1, 2)
                         for gh, gw in grids]).double()
        ang = torch.cat([pos[:, :1] * base[0::2][None], pos[:, 1:] * base[1::2][None]], dim=-1)  # [N, hd/2]
        cos, sin = torch.cos(ang).float().to(self.dev), torch.sin(ang).float().to(self.dev)
        sizes = [gh * gw for gh, gw in grids]

        def rope(t):  # [N, nh, hd]
            t2 = t.float().view(*t.shape[:-1], hd // 2, 2)
            re, im_ = t2[..., 0], t2[..., 1]
            c, s = cos[:, None], sin[:, None]
            return self.r(torch.stack([re * c - im_ * s, re * s + im_ * c], -1).view(t.shape))

        for li in range(L):
            lp = f"vision_encoder.transformer.layers.{li}."
            h = self.rms(x, self.p(lp + "attention_norm.weight"), 1e-5)
            q = rope(self.lin(h, self.w_bf16(lp + "attention.wq")).view(-1, nh, hd))
            k = rope(self.lin(h, self.w_bf16(lp + "attention.wk")).view(-1, nh, hd))
            v = self.lin(h, self.w_bf16(lp + "attention.wv")).view(-1, nh, hd)
            o = torch.empty_like(q)
            off = 0
            for n in sizes:  # attention within each image
                sl = slice(off, off + n)
                lg = torch.einsum("qhd,khd->hqk", q[sl], k[sl]) * hd ** -0.5
                o[sl] = torch.einsum("hqk,khd->qhd", torch.softmax(lg, -1), v[sl])
                off += n
            x = self.r(x + self.lin(self.r(o.reshape(-1, Dv)), self.w_bf16(lp + "attention.wo")))
            h = self.rms(x, self.p(lp + "ffn_norm.weight"), 1e-5)
            g1 = self.lin(h, self.w_bf16(lp + "feed_forward.w1"))
            g3 = self.lin(h, self.w_bf16(lp + "feed_forward.w3"))
            x = self.r(x + self.lin(self.r(F.silu(g1) * g3), self.w_bf16(lp + "feed_forward.w2")))
            tap(f"vision-layer-{li:02d}", x)
        x = self.rms(x, self.p("pre_mm_projector_norm.weight"))
        tap("vision-pre-norm", x)
        # 2x2 merge: per image, each 2x2 block of the grid becomes one row, channel-major (d * 4 + 2 i + j).
        merged, off = [], 0
        for (gh, gw), n in zip(grids, sizes):
            g = x[off:off + n].view(gh // 2, 2, gw // 2, 2, Dv).permute(0, 2, 4, 1, 3).reshape(-1, Dv * 4)
            merged.append(g)
            off += n
        m = self.lin(torch.cat(merged), self.w_bf16("patch_merger.merging_layer"))
        tap("vision-merged", m)
        h1 = self.lin(m, self.w_bf16("vision_language_adapter.w_in"))
        h1 = self.r(F.gelu(h1, approximate="tanh"))
        return self.lin(h1, self.w_bf16("vision_language_adapter.w_out"))

    def head_scores(self, h, tokens, top_k, offset=1):
        """(lse, target logit, top ids, top logits) of FP32 logits h @ output^T, position p scored against
        tokens[p + offset]."""
        P = h.shape[0]
        head = self.ck.raw("output.weight").to(self.dev).float()
        lse = torch.empty(P, dtype=torch.float64)
        target = torch.full((P,), math.nan, dtype=torch.float64)
        ids = torch.empty(P, top_k, dtype=torch.int32)
        vals = torch.empty(P, top_k, dtype=torch.float64)
        for s in range(0, P, 256):
            e = min(P, s + 256)
            logits = F.linear(h[s:e].float(), head).double()
            lse[s:e] = torch.logsumexp(logits, -1).cpu()
            tgt_pos = torch.arange(s, e) + offset
            ok = tgt_pos < len(tokens)
            if ok.any():
                tt = tokens[tgt_pos[ok]].to(self.dev)
                target[s:e][ok] = logits[ok.to(self.dev)].gather(1, tt[:, None]).squeeze(1).cpu()
            v, i = logits.topk(top_k, -1)
            ids[s:e], vals[s:e] = i.int().cpu(), v.cpu()
        return lse, target, ids, vals


def write_dist(path, lse, target, ids, vals, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".bin"), "wb") as fh:
        fh.write(lse.float().numpy().tobytes())
        fh.write(target.float().numpy().tobytes())
        fh.write(ids.numpy().astype("<i4").tobytes())
        fh.write(vals.float().numpy().tobytes())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def run(args):
    root = pathlib.Path(args.model)
    params = json.loads((root / "params.json").read_text())
    if args.threads:
        torch.set_num_threads(args.threads)
    # Full FP32 on CUDA too: no TF32 in matmuls or (cuDNN) convolutions.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = Checkpoint(root)
    ref = Reference(ck, params, args)
    jobs = []
    if args.prompt_ids:
        jobs.append((None, torch.tensor(json.loads(args.prompt_ids), dtype=torch.long), None, 0))
    for f in args.fixture or []:
        f = pathlib.Path(f)
        seq = json.loads((f / "sequence.json").read_text())
        toks = torch.tensor(seq["tokens"], dtype=torch.long)
        if args.limit:
            toks = toks[:args.limit]
        imgs = sorted(f.glob("image-*.npy"))
        images = [torch.from_numpy(np.load(p)) for p in imgs] if imgs else None
        jobs.append((f, toks, images, seq["prompt_len"]))
    t_all = time.time()
    if args.replay:
        with torch.no_grad():
            replay(ref, jobs[0][1], jobs[0][2], pathlib.Path(args.replay))
        return
    with torch.no_grad():
        for f, toks, images, prompt_len in jobs:
            t0 = time.time()
            name = f.name if f is not None else "prompt"
            print(f"{name}: {len(toks)} tokens, mode {args.mode}, scan {args.scan}, device {args.device}, "
                  f"{torch.get_num_threads()} threads", flush=True)
            if args.vision_only:
                taps = {}
                img_emb = ref.vision(images, taps)
                d = pathlib.Path(args.dump_dir) / name
                d.mkdir(parents=True, exist_ok=True)
                for k, v in taps.items():
                    np.save(d / f"{k}.npy", v.numpy())
                np.save(d / "image-embeds.npy", img_emb.float().cpu().numpy())
                print(f"{name}: {img_emb.shape[0]} image rows, {len(taps)} taps, {time.time() - t0:.1f}s", flush=True)
                continue
            if args.mtp_h:
                # Another engine's trunk output (FP32 [T, D] raw): only the MTP layer runs here.
                hf = pathlib.Path(args.mtp_h) / f"{name}{args.mtp_h_suffix}-h.f32"
                h = torch.from_numpy(np.fromfile(hf, "<f4").reshape(len(toks), -1)).to(ref.dev)
                img_emb = ref.vision(images) if images else None
                outs = ref.mtp(toks, h, args.mtp, img_emb)
                meta = {"engine": "quench6k-mistral5-ref", "format": "oracle.distributions/1", "prompt_len": prompt_len,
                        "top_k": args.top_k, "precision": args.mode, "hidden": str(hf.name), "device": args.device}
                for d, hm in enumerate(outs, start=1):
                    Pd = len(toks) - d - 1
                    lse, target, ids, vals = ref.head_scores(hm[:Pd], toks, args.top_k, offset=d + 1)
                    meta2 = dict(meta, positions=Pd, mtp_step=d, mode="teacher_forced_mtp")
                    write_dist(pathlib.Path(args.out) / f"{name}{args.suffix}-mtp{d}", lse, target, ids, vals, meta2)
                    acc = (ids[:, 0].long() == toks[d + 1:d + 1 + Pd]).float().mean().item()
                    print(f"{name}: MTP step {d} on {hf.name}: top-1 {acc:.3f} of {Pd} positions, "
                          f"{time.time() - t0:.1f}s", flush=True)
                continue
            img_emb = ref.vision(images) if images else None
            h = ref.forward(toks, img_emb, tag=name)
            if args.dump_dir:
                d = pathlib.Path(args.dump_dir) / name
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / "final.npy", h.float().cpu().numpy())
                if img_emb is not None:
                    np.save(d / "image-embeds.npy", img_emb.float().cpu().numpy())
            if f is None:
                lse, _, ids, vals = ref.head_scores(h[-1:], toks, 10)
                print("next token after the prompt:")
                for v, i in zip(vals[0].tolist(), ids[0].tolist()):
                    print(f"  {math.exp(v - lse[0].item()):7.4f} {i:6d}")
                continue
            P = len(toks) - 1
            lse, target, ids, vals = ref.head_scores(h[:P], toks, args.top_k)
            meta = {"engine": "quench6k-mistral5-ref", "format": "oracle.distributions/1", "mode": "teacher_forced",
                    "positions": P, "prompt_len": prompt_len, "top_k": args.top_k, "precision": args.mode,
                    "scan": args.scan, "ablate": sorted(ref.ablate), "blocks": len(ref.blocks), "device": args.device,
                    "seconds": round(time.time() - t0, 1)}
            out = pathlib.Path(args.out) / f"{name}{args.suffix}"
            write_dist(out, lse, target, ids, vals, meta)
            nll = (lse - target).mean().item()
            print(f"{name}: {P} positions, mean NLL {nll:.4f}, PPL {math.exp(nll):.3f}, {time.time() - t0:.1f}s",
                  flush=True)
            if args.mtp:
                outs = ref.mtp(toks, h, args.mtp, img_emb)
                for d, hm in enumerate(outs, start=1):
                    Pd = len(toks) - d - 1
                    lse, target, ids, vals = ref.head_scores(hm[:Pd], toks, args.top_k, offset=d + 1)
                    meta2 = dict(meta, positions=Pd, mtp_step=d, mode="teacher_forced_mtp")
                    write_dist(pathlib.Path(args.out) / f"{name}{args.suffix}-mtp{d}", lse, target, ids, vals, meta2)
                    acc = (ids[:, 0].long() == toks[d + 1:d + 1 + Pd]).float().mean().item()
                    print(f"{name}: MTP step {d}: top-1 = token p+{d + 1} at {acc:.3f} of {Pd} positions, "
                          f"mean NLL {(lse - target).mean().item():.3f}", flush=True)
    print(f"total {time.time() - t_all:.1f}s, peak RSS {peak_rss_gib():.1f} GiB", flush=True)


def replay(ref, toks, images, d):
    """Run each block on another engine's dumped input streams (streams-NN.npy: the [T, 3 * D] streams after
    block NN) and compare the block's output with that engine's next dump: the error of one block alone."""
    img_emb = ref.vision(images) if images else None
    S = ref.stream(ref.embed(toks, img_emb)[:, None, :].repeat(1, ref.nS, 1))
    T = len(toks)
    for bi, b in enumerate(ref.blocks):
        f = d / f"streams-{bi:02d}.npy"
        if not f.exists():
            break
        want = torch.from_numpy(np.load(f)).float().to(ref.dev)[:T].view(T, ref.nS, -1)
        out = ref.block(S, b)
        err = (out - want).reshape(T, -1)
        rel = err.norm(dim=1) / want.reshape(T, -1).norm(dim=1).clamp_min(1e-30)
        # The update this block wrote (output minus input), and how well it matches.
        du_ref, du_want = (out - S).reshape(T, -1), (want - S).reshape(T, -1)
        rel_u = (du_ref - du_want).norm(dim=1) / du_want.norm(dim=1).clamp_min(1e-30)
        print(f"block {bi:2d} ({b[1]}{b[3] or ''}): streams rel L2 mean {rel.mean():.2e} max {rel.max():.2e}; "
              f"update rel L2 mean {rel_u.mean():.2e} max {rel_u.max():.2e} (pos {int(rel_u.argmax())})", flush=True)
        S = want


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixture", nargs="+", help="fixture directories (sequence.json, optional image-N.npy)")
    ap.add_argument("--prompt-ids", help="a JSON list of token ids: print the next-token candidates")
    ap.add_argument("--out", help="output directory: <fixture><suffix>.{bin,json}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--mode", choices=("A", "B", "C"), default="A")
    ap.add_argument("--scan", choices=("fp32", "fp64"), default="fp32", help="GDP state and recurrence dtype")
    ap.add_argument("--mtp", type=int, default=0, help="also score the MTP head for this many chained steps")
    ap.add_argument("--mtp-h", help="only the MTP layer, on another engine's trunk output <dir>/<fixture><suffix>-h.f32")
    ap.add_argument("--mtp-h-suffix", default="", help="the suffix of the --mtp-h files")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N tokens")
    ap.add_argument("--blocks", type=int, default=0, help="run only the first N blocks (debugging)")
    ap.add_argument("--chunk", type=int, default=64, help="query rows per attention chunk")
    ap.add_argument("--dump-blocks", type=int, nargs="*", help="save the streams after these blocks")
    ap.add_argument("--dump-dir")
    ap.add_argument("--vision-only", action="store_true", help="only the vision encoder: its activations and "
                    "embeddings to --dump-dir/<fixture>/vision-*.npy, image-embeds.npy")
    ap.add_argument("--replay", help="per-block check against another engine's stream dumps in this directory")
    ap.add_argument("--ablate", nargs="*", choices=("hh-major", "beta-reverse", "decay-all", "shortcut-after", "moe-a16", "qk-fp32"),
                    help="semantic ablations (each should raise the perplexity) and moe-a16: W4A16 routed experts")
    args = ap.parse_args()
    if args.fixture and not args.out and not args.replay:
        ap.error("--fixture needs --out")
    run(args)


if __name__ == "__main__":
    main()
