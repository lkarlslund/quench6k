#!/usr/bin/env python3
"""Checks the Mistral 5 projection overlay (an abliteration edit file applied at run time) against explicitly
edited weights, on the engine's own activations.

Run the engine with QUENCH6K_M5_DUMP_OVERLAY=DIR (e.g. `quench6k mistral5 score --adapter EDIT --limit 64` on a
fixture): for each edited block it dumps the residual writers' inputs and their outputs before (y, y2) and after
(yp) the projection. Here, per dumped block, the writers' weights come from the checkpoint as the engine runs them
(BF16 as stored; MXFP8 tensors E4M3 x their power-of-two scale), the edit W' = W - B diag(s) B^T W is made
explicitly in FP64 and rounded to FP32, and W' x is compared with the engine's projected output. The engine's
unedited output against W x gives the floor (the GEMM's own rounding; the activations taken in FP32 or rounded to
BF16, whichever reproduces the engine's unedited output). The mixer group's writer is the mixer's `wo`; the FFN
group's are a MoE's `routed_expert_up_proj` and `shared_experts.w2` (one write adds both outputs) or a dense FFN's
`w2`. The basis component the edited output keeps, against the unedited one's, should be |1 - s|.
"""

import argparse
import json
import pathlib
import struct
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mistral5_ref import Checkpoint, mxfp8_weight, pattern_blocks  # noqa: E402

D = 3072


def read_edit(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    header.pop("__metadata__", None)
    out = {}
    for name, t in header.items():
        a, b = t["data_offsets"]
        out[name] = torch.frombuffer(bytearray(data[a:b]), dtype=torch.float32).reshape(t["shape"]).double()
    return out


def weight(ck, name):
    w = ck.raw(f"{name}.weight")
    if ck.has(f"{name}.qscale_weight"):
        return mxfp8_weight(w, ck.raw(f"{name}.qscale_weight")).double()
    return w.double()


def load(dump, tag, name, width):
    p = dump / f"{tag}-{name}.f32"
    v = torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.float32)
    return v.reshape(-1, width).double()


def bf16(x):
    return x.float().bfloat16().double()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--edit", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path, required=True)
    ap.add_argument("--blocks", type=int, nargs="+", required=True)
    args = ap.parse_args()
    params = json.loads((args.model / "params.json").read_text())
    blocks = pattern_blocks(params["hybrid_layer_pattern"])
    ck = Checkpoint(args.model)
    edit = read_edit(args.edit)
    worst = 0.0
    for bi in args.blocks:
        B, s = edit[f"B.{bi}"], edit[f"s.{bi}"]
        P = B @ torch.diag(s) @ B.T
        m, _, fl, ffn = blocks[bi]
        groups = [("mixer", [(f"layers.{m}.attention.wo", "x")])]
        if ffn == "E":
            groups.append(("ffn", [(f"layers.{m}.routed_expert_up_proj", "xu"), (f"layers.{m}.shared_experts.w2", "xs")]))
        elif ffn == "-":
            groups.append(("ffn", [(f"layers.{fl}.ffn.ffn.w2", "x")]))
        for group, writers in groups:
            tag = f"b{bi:02}-{group}"
            y = load(args.dump, tag, "y", D)
            yp = load(args.dump, tag, "yp", D)
            y2p = args.dump / f"{tag}-y2.f32"
            y2 = load(args.dump, tag, "y2", D) if y2p.exists() else torch.zeros_like(y)
            got, got_edit = y + y2, yp + y2
            best = None
            # The activations as the GEMM takes them: FP32 (split into BF16 hi + lo) or rounded to BF16, whichever
            # reproduces the engine's unedited output.
            for act, cast in (("fp32", lambda x: x), ("bf16", bf16)):
                ref, ref_edit = 0, 0
                for name, xn in writers:
                    W = weight(ck, name)
                    x = cast(load(args.dump, tag, xn, W.shape[1]))
                    We = (W - P @ W).float().double()  # the edited weights, FP32
                    ref = ref + x @ W.T
                    ref_edit = ref_edit + x @ We.T
                scale = ref.norm(dim=1).clamp_min(1e-30)
                floor = ((got - ref).norm(dim=1) / scale).max().item()
                err = ((got_edit - ref_edit).norm(dim=1) / scale).max().item()
                if best is None or floor < best[0]:
                    best = (floor, err, act)
            floor, err, act = best
            # The edited output's component in the basis, against the unedited one's: 1 - s.
            left = ((got_edit @ B).norm() / (got @ B).norm()).item()
            worst = max(worst, err)
            print(f"block {bi:2} {group:5} ({', '.join(n.split('.', 2)[2] for n, _ in writers)}): "
                  f"engine edited vs W'x rel {err:.2e}, engine base vs Wx rel {floor:.2e} (floor, {act} x), "
                  f"basis component kept {left:.4f} (1 - s = {1 - s[0].item():.4f}), rows {y.shape[0]}")
    print(f"worst edited relative error {worst:.2e}")


if __name__ == "__main__":
    main()
