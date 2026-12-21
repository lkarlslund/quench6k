#!/usr/bin/env python3
"""Precise reference of the Muse Glimmer 1.5 vision path (own implementation, CPU): the stored NVFP4-package weights
dequantized exactly (MXFP8 e4m3 x 2^(s - 127); NVFP4 e2m1 x e4m3 x ws2; BF16 as is), every activation in FP32 (or
FP64 with --fp64), no activation quantization, no BF16 rounding. Input: a reference image dir (pixel_values.npy,
grid_thw.npy). Output: rows.npy FP32 [tokens, 6656] after the weightless RMSNorm.

    python -I tools/ref/muse_vision_ref.py MODEL_DIR IMAGE_DIR OUT.npy [--fp64]
"""
import json
import math
import sys

import numpy as np
import torch
from safetensors import safe_open

model, img, out = sys.argv[1:4]
dt = torch.float64 if "--fp64" in sys.argv else torch.float32
dump = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None


def save(name, t):
    if dump:
        import os
        os.makedirs(dump, exist_ok=True)
        np.save(f"{dump}/{name}.npy", t.to(torch.float32).numpy())
torch.set_num_threads(32)

idx = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
handles = {}


def raw(name):
    f = idx[name]
    if f not in handles:
        handles[f] = safe_open(f"{model}/{f}", "pt")
    return handles[f].get_tensor(name)


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)


def mx8(base):
    w = raw(f"{base}.weight").to(torch.float64)
    s = raw(f"{base}.weight_scale_inv").to(torch.float64)
    w = w.view(w.shape[0], -1, 32) * torch.exp2(s - 127)[..., None]
    return w.view(w.shape[0], -1).to(dt)


def nvfp4(base):
    c = raw(f"{base}.weight")
    lo, hi = (c & 15).long(), (c >> 4).long()
    v = torch.stack([E2M1[lo], E2M1[hi]], -1).view(c.shape[0], -1)
    s = raw(f"{base}.weight_scale").to(torch.float64)
    v = v.view(v.shape[0], -1, 16) * s[..., None]
    return (v.view(v.shape[0], -1) * raw(f"{base}.weight_scale_2").to(torch.float64)).to(dt)


def bf(name):
    return raw(name).to(dt)


def ln(x, base):
    m = x.mean(-1, keepdim=True)
    v = ((x - m) ** 2).mean(-1, keepdim=True)
    return (x - m) / torch.sqrt(v + 1e-5) * bf(f"{base}.weight") + bf(f"{base}.bias")


def gelu(x):
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


g = np.load(f"{img}/grid_thw.npy").reshape(-1)
gh, gw = int(g[1]), int(g[2])
n = gh * gw
pix = torch.from_numpy(np.load(f"{img}/pixel_values.npy")).to(dt)
T = "model.vision_tower."
x = pix @ bf(f"{T}patch_embedder.patch_embedding.weight").T

# Bilinear position table, "ij": row (y + .5) 32 / gh - .5, column (x + .5) 32 / gw - .5, zero outside.
tab = bf(f"{T}patch_embedder.position_embedding_table.weight").view(32, 32, -1)


def axis(gsz):
    p = (np.arange(gsz) + 0.5) * (32 / gsz) - 0.5
    f = np.floor(p).astype(np.int64)
    return f, p - f


hf, hr = axis(gh)
wf, wr = axis(gw)
pos = torch.zeros(gh, gw, tab.shape[-1], dtype=dt)
for dy, wy in ((0, 1 - hr), (1, hr)):
    for dx, wx in ((0, 1 - wr), (1, wr)):
        rows, cols = hf + dy, wf + dx
        vr = (rows >= 0) & (rows < 32)
        vc = (cols >= 0) & (cols < 32)
        t = tab[np.clip(rows, 0, 31)][:, np.clip(cols, 0, 31)]
        wgt = torch.from_numpy(np.outer(wy * vr, wx * vc)).to(dt)
        pos += t * wgt[..., None]
x = ln(x + pos.view(n, -1), f"{T}ln_pre")
save("vision-embed", x)

# 2D RoPE: pair (j, j + 48), angle (col + 1) f_j (j < 24) or (row + 1) f_(j - 24), f_i = 1e4^(-2i / 48).
r_, c_ = np.divmod(np.arange(n), gw)
f = 10000.0 ** (-np.arange(0, 48, 2) / 48)
ang = np.concatenate([np.outer(c_ + 1, f), np.outer(r_ + 1, f)], 1)
cos, sin = torch.from_numpy(np.cos(ang)).to(dt), torch.from_numpy(np.sin(ang)).to(dt)


def rope(t):  # [n, 16, 96]
    a, b = t[..., :48], t[..., 48:]
    c, s = cos[:, None], sin[:, None]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


# Window tiles of 32 x 32 patches.
tile = torch.from_numpy((r_ // 32) * ((gw + 31) // 32) + c_ // 32)
cfg = json.load(open(f"{model}/config.json"))["vision_config"]["layer_types"]


def attend(q, k, v, groups):
    o = torch.empty_like(q)
    for gid in groups:
        sel = (tile == gid).nonzero().squeeze(1) if gid is not None else torch.arange(n)
        for h in range(16):
            s = (q[sel, h] @ k[sel, h].T) / math.sqrt(96)
            o[sel, h] = torch.softmax(s, -1) @ v[sel, h]
    return o


tiles = sorted(set(tile.tolist()))
for li in range(50):
    p = f"{T}layers.{li}."
    h = ln(x, f"{p}norm1")
    q = (h @ mx8(f"{p}attn.q_proj").T + bf(f"{p}attn.q_proj.bias")).view(n, 16, 96)
    k = (h @ mx8(f"{p}attn.k_proj").T + bf(f"{p}attn.k_proj.bias")).view(n, 16, 96)
    v = (h @ mx8(f"{p}attn.v_proj").T + bf(f"{p}attn.v_proj.bias")).view(n, 16, 96)
    q, k = rope(q), rope(k)
    o = attend(q, k, v, [None] if cfg[li] == "full_attention" else tiles).reshape(n, -1)
    x = x + o @ mx8(f"{p}attn.proj").T + bf(f"{p}attn.proj.bias")
    h = ln(x, f"{p}norm2")
    h = gelu(h @ nvfp4(f"{p}mlp.fc1").T + bf(f"{p}mlp.fc1.bias"))
    x = x + h @ mx8(f"{p}mlp.fc2").T + bf(f"{p}mlp.fc2.bias")
    if li in (0, 1, 3, 10, 25, 48, 49):
        save(f"vision-layer-{li:02d}", x)
    print(f"\rlayer {li}", end="", file=sys.stderr, flush=True)
x = ln(x, f"{T}ln_post")
save("vision-post", x)
# 2 x 2 merge: column c * 4 + dy * 2 + dx.
x = x.view(gh // 2, 2, gw // 2, 2, -1).permute(0, 2, 4, 1, 3).reshape(n // 4, -1)
x = gelu(x @ bf("model.vision_adapter.fc1.weight").T)
x = gelu(x @ bf("model.vision_adapter.fc2.weight").T)
x = x @ bf("model.vision_projection.weight").T
x = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)
np.save(out, x.to(torch.float32).numpy())
print(f"\n{img}: {tuple(x.shape)} -> {out}", file=sys.stderr)
