#!/usr/bin/env python3
"""Muse Glimmer 1.5's DFlash2 drafter in FP32 on dequantized weights: an independent reference for the engine's
drafter (crates/engine/src/muse/dflash.rs), written from the checkpoint's config.json and tensors.

Input: `quench6k muse draft-dump` output, per fixture taps.bin (BF16 [positions, 5, 6656], the target's residual
after layers 1, 13, 25, 37, 49 from position pos_lo) and drafts.json (per cut: position p, anchor = token at p,
the engine's drafts, their probabilities, each block row's top-16 ids / logits and the selector's projection).

The drafter at a cut p (block positions p .. p + 15, block tokens [anchor, mask x 15]):
- Context, positions c in [max(0, p - 2047), p): x_c = hidden_norm(fc(concat of the 5 taps)) (RMSNorm with a plain
  gain, eps 1e-5); per layer K_c = rope(k_norm(k_proj x_c)), V_c = v_proj x_c.
- Block rows h_i = the target's embedding row of the token (NVFP4 dequantized, no norm, no scale).
- Layer: n = rms(h) w_in; coefficients a = kernel_projection(n) viewed [2 sides, 2 taps, 416 groups of 16];
  conv_s(x)_i = sum_t (base_s[t] + a_s[i, t, group]) x_{i - t} over taps t with i >= t (rows of the block);
  u = conv_0(n); q, k, v projections of u, q / k per-head RMSNorm with gain then NeoX RoPE (theta 5e5) at the block
  positions; non-causal attention: row i sees every block key and context keys at positions > p + i - 2048
  (scale 1 / sqrt(128), GQA 4:1); h += conv_1(o_proj(attention)). The same around the MLP (post-attention norm,
  mlp_conv, down(silu(gate) * up)).
- Final: hn = rms(h) w_norm; logits = the target's lm_head(hn) raw (no multiplier, no soft cap); top 16 per row;
  hp = hidden_projection(hn) [256].
- Selector: from the anchor, step i (block row i + 1) scores candidate c after predecessor a as
  logit[c] + sum_r P[a, r] hp[r] S[c, r] (P, S: the predecessor / successor codebooks) and takes the best.

Checks: the drafts equal the engine's (a difference is reported with the reference's score margin at that step, so
near ties can be told from errors); candidate sets; logits and hp agreement (max abs, relative RMS).

    python -I tools/ref/muse_dflash_ref.py --model $M --drafter $A --dump scratch/dump [--device cuda]
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from muse_ref import Checkpoint, nvfp4_weight  # noqa: E402

TEXT = "model.language_model."
TAPS = [1, 13, 25, 37, 49]


class Drafter:
    def __init__(self, ck, cfg, target, dev):
        self.ck, self.cfg, self.target, self.dev = ck, cfg, target, dev
        self.D = cfg["hidden_size"]
        self.hd = cfg["head_dim"]
        self.qh = cfg["num_attention_heads"]
        self.kvh = cfg["num_key_value_heads"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.window = cfg["sliding_window"]
        dc = cfg["dflash_config"]
        self.block = dc["block_size"]
        self.group = dc["conv_group_size"]
        self.taps = dc["conv_kernel_size"]
        self.mask = dc["mask_token_id"]
        assert dc["target_layer_ids"] == TAPS
        self.w = {}
        self.head = None

    def t(self, name):
        if name not in self.w:
            self.w[name] = self.ck.raw(name).to(self.dev)
        return self.w[name]

    def lin(self, name):
        key = name + "#w"
        if key not in self.w:
            if self.ck.has(name + ".weight_scale"):
                self.w[key] = nvfp4_weight(self.t(name + ".weight"), self.t(name + ".weight_scale"),
                                           self.t(name + ".weight_scale_2"), torch.float32)
            else:
                self.w[key] = self.t(name + ".weight").float()
        return self.w[key]

    def norm(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w.float()

    def rope(self, x, pos):
        half = self.hd // 2
        inv = self.theta ** (-torch.arange(0, half, dtype=torch.float64, device=self.dev) * 2.0 / self.hd)
        ang = pos.to(self.dev, torch.float64)[:, None] * inv[None, :]
        cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    def conv(self, x, coef, base):
        """x [B, D]; coef [B, taps, groups]; base [taps, D]."""
        B, D = x.shape
        k = base.float()[None] + coef.repeat_interleave(self.group, -1)  # [B, taps, D]
        out = k[:, 0] * x
        for t in range(1, self.taps):
            shifted = torch.zeros_like(x)
            shifted[t:] = x[:-t]
            out = out + k[:, t] * shifted
        return out

    def target_embed(self, toks):
        n = TEXT + "embed_tokens"
        idx = torch.tensor(toks, dtype=torch.long)
        rows = [nvfp4_weight(self.target.raw(n + ".weight", (i, i + 1)).to(self.dev),
                             self.target.raw(n + ".weight_scale", (i, i + 1)).to(self.dev),
                             self.target.raw(n + ".weight_scale_2").to(self.dev), torch.float32) for i in idx.tolist()]
        return torch.cat(rows)

    def target_head(self, hn):
        if self.head is None:
            self.head = nvfp4_weight(self.target.raw("lm_head.weight").to(self.dev),
                                     self.target.raw("lm_head.weight_scale").to(self.dev),
                                     self.target.raw("lm_head.weight_scale_2").to(self.dev), torch.float32)
        return hn @ self.head.T

    def context(self, taps, pos):
        """taps [C, 5, D] (FP32 of BF16) at positions pos [C] -> per layer (K [C, kvh, hd], V)."""
        x = self.norm(taps.reshape(taps.shape[0], -1) @ self.lin("fc").T, self.t("hidden_norm.weight"))
        kv = []
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"layers.{i}.self_attn."
            k = (x @ self.lin(p + "k_proj").T).view(-1, self.kvh, self.hd)
            k = self.rope(self.norm(k, self.t(p + "k_norm.weight")), pos)
            v = (x @ self.lin(p + "v_proj").T).view(-1, self.kvh, self.hd)
            kv.append((k, v))
        return kv

    def block_pass(self, kv, ctx_pos, p, anchor):
        B = self.block
        toks = [anchor] + [self.mask] * (B - 1)
        h = self.target_embed(toks)
        bpos = torch.arange(p, p + B, device=self.dev)
        G = self.D // self.group
        # Visibility of context keys per block row: position > p + i - window.
        vis = ctx_pos[None, :].to(self.dev) > (bpos[:, None] - self.window)
        for i in range(self.cfg["num_hidden_layers"]):
            L = f"layers.{i}."
            n = self.norm(h, self.t(L + "input_layernorm.weight"))
            a = (n @ self.lin(L + "attention_conv.kernel_projection").T).view(B, 2, self.taps, G)
            base = self.t(L + "attention_conv.base_kernel")
            u = self.conv(n, a[:, 0], base[0])
            p_ = L + "self_attn."
            q = self.rope(self.norm((u @ self.lin(p_ + "q_proj").T).view(B, self.qh, self.hd), self.t(p_ + "q_norm.weight")), bpos)
            k = self.rope(self.norm((u @ self.lin(p_ + "k_proj").T).view(B, self.kvh, self.hd), self.t(p_ + "k_norm.weight")), bpos)
            v = (u @ self.lin(p_ + "v_proj").T).view(B, self.kvh, self.hd)
            K = torch.cat([kv[i][0], k])
            V = torch.cat([kv[i][1], v])
            m = torch.cat([vis, torch.ones(B, B, dtype=torch.bool, device=self.dev)], 1)  # [B, S]
            rep = self.qh // self.kvh
            Kx = K.repeat_interleave(rep, 1)  # [S, qh, hd]
            Vx = V.repeat_interleave(rep, 1)
            s = torch.einsum("bhd,shd->hbs", q, Kx) / math.sqrt(self.hd)
            s = s.masked_fill(~m[None], float("-inf"))
            att = torch.einsum("hbs,shd->bhd", s.softmax(-1), Vx).reshape(B, -1)
            o = att @ self.lin(p_ + "o_proj").T
            h = h + self.conv(o, a[:, 1], base[1])
            n = self.norm(h, self.t(L + "post_attention_layernorm.weight"))
            a = (n @ self.lin(L + "mlp_conv.kernel_projection").T).view(B, 2, self.taps, G)
            base = self.t(L + "mlp_conv.base_kernel")
            u = self.conv(n, a[:, 0], base[0])
            mm = L + "mlp."
            y = torch.nn.functional.silu(u @ self.lin(mm + "gate_proj").T) * (u @ self.lin(mm + "up_proj").T)
            y = y @ self.lin(mm + "down_proj").T
            h = h + self.conv(y, a[:, 1], base[1])
        hn = self.norm(h, self.t("norm.weight"))
        logits = self.target_head(hn)
        hp = hn @ self.lin("candidate_selector.hidden_projection").T
        return logits, hp

    def select(self, logits, hp, anchor, k=16):
        vals, ids = logits.topk(k, -1)
        P = self.t("candidate_selector.predecessor_codebook")
        S = self.t("candidate_selector.successor_codebook")
        pred, drafts, margins = anchor, [], []
        for i in range(self.block - 1):
            r = i + 1
            sc = vals[r] + (P[pred].float()[None] * hp[r][None] * S[ids[r]].float()).sum(-1)
            top = sc.topk(2)
            margins.append(float(top.values[0] - top.values[1]))
            pred = int(ids[r][int(sc.argmax())])
            drafts.append(pred)
        return drafts, margins, ids, vals


def agreement(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.abs(a - b).max()), float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--drafter", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((args.drafter / "config.json").read_text())
    d = Drafter(Checkpoint(args.drafter), cfg, Checkpoint(args.model), args.device)
    D = d.D
    ok_all, worst = True, (0.0, 0.0)
    tot = same = 0
    for fx in sorted(p for p in args.dump.iterdir() if (p / "drafts.json").exists()):
        meta = json.loads((fx / "drafts.json").read_text())
        raw = np.fromfile(fx / "taps.bin", dtype=np.uint16).reshape(meta["positions"], len(TAPS), D)
        taps = torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32)).to(args.device)
        lo = meta["pos_lo"]
        for cut in meta["cuts"]:
            p = cut["pos"]
            c0 = max(0, p - (d.window - 1))
            ctx_pos = torch.arange(c0, p)
            with torch.no_grad():
                kv = d.context(taps[c0 - lo:p - lo], ctx_pos.to(args.device))
                logits, hp = d.block_pass(kv, ctx_pos, p, cut["anchor"])
                drafts, margins, ids, vals = d.select(logits, hp, cut["anchor"])
            e_ids = np.array(cut["ids"]).reshape(d.block, 16)
            e_vals = np.array(cut["vals"]).reshape(d.block, 16)
            e_hp = np.array(cut["hp"]).reshape(d.block, -1)
            # Engine logits of the reference's candidates are not dumped: compare the top-16 values by rank and
            # the candidate sets.
            r_ids = ids.cpu().numpy()
            set_same = sum(len(set(e_ids[r]) & set(r_ids[r])) for r in range(1, d.block))
            lv = agreement(e_vals[1:], vals.cpu().numpy()[1:])
            hv = agreement(e_hp[1:], hp.cpu().numpy()[1:])
            worst = (max(worst[0], lv[1]), max(worst[1], hv[1]))
            eng = cut["drafts"]
            k = next((i for i in range(len(eng)) if eng[i] != drafts[i]), None)
            tot += len(eng)
            same += len(eng) if k is None else k
            note = "identical" if k is None else f"first difference at draft {k} (engine {eng[k]}, reference {drafts[k]}, reference margin {margins[k]:.4f})"
            if k is not None and margins[k] > 0.05:
                ok_all = False
            print(f"{fx.name} p {p}: drafts {note}; candidates {set_same}/{16 * (d.block - 1)} shared; "
                  f"top-16 logits max |d| {lv[0]:.4f} rel {lv[1]:.2e}; hp max |d| {hv[0]:.4f} rel {hv[1]:.2e}")
            # Matching drafts accepted by the target sequence, for context.
            tn = cut.get("target_next") or []
            acc = next((i for i in range(min(len(tn), len(drafts))) if tn[i] != drafts[i]), min(len(tn), len(drafts)))
            print(f"  reference drafts accepted by the stored sequence: {acc}")
    print(f"drafts equal before the first difference: {same}/{tot}; worst relative RMS: logits {worst[0]:.2e}, hp {worst[1]:.2e}")
    print("draft reference check: " + ("OK (differences only at near ties)" if ok_all else "DIFFERENCES"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
