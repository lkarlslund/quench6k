#!/usr/bin/env python3
"""Checks the Muse Glimmer projection overlay (an abliteration edit file applied at run time) against explicitly
edited weights, on the engine's own activations.

Run the engine with QUENCH6K_MUSE_DUMP_OVERLAY=DIR (e.g. `quench6k muse score --adapter EDIT --mlp bf16 --limit 64`
on a fixture; `--mlp bf16` so that the MLP's down projection takes BF16 inputs the dump can hold): for each edited
writer it dumps the writer's input (x, BF16) and its output before (y) and after (yp) the projection. Here, per
dumped writer, the weight comes from the checkpoint as the engine runs it (NVFP4 dequantized exactly), the edit
W' = (I - s V V^T) W is made explicitly in FP64, and W' x (FP64) is compared with the engine's projected output; the
engine's unedited output against W x (FP64) gives the floor (the GEMM's own rounding). The component along V the
edited output keeps, against the unedited one's, should be |1 - s|.
"""

import argparse
import json
import pathlib
import struct
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from muse_ref import TEXT, Checkpoint, nvfp4_weight  # noqa: E402

D = 6656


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


def load(dump, tag, name, width):
    p = dump / f"{tag}-{name}.f32"
    v = torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.float32)
    return v.reshape(-1, width).double()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--edit", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    args = ap.parse_args()
    ck = Checkpoint(args.model)
    edit = read_edit(args.edit)
    worst, checked = 0.0, 0
    for i in args.layers:
        for kind, prefix in (("attn", f"{TEXT}layers.{i}.self_attn.o_proj"), ("mlp", f"{TEXT}layers.{i}.mlp.down_proj")):
            tag = f"l{i:02}-{kind}"
            if not (args.dump / f"{tag}-x.f32").exists():
                print(f"layer {i:2} {kind:4}: no dump (the MLP input is dumped with --mlp bf16 only)")
                continue
            V, s = edit[f"V.layers.{i}.{kind}.V"], edit[f"V.layers.{i}.{kind}.s"]
            W = nvfp4_weight(ck.raw(prefix + ".weight"), ck.raw(prefix + ".weight_scale"), ck.raw(prefix + ".weight_scale_2"),
                             torch.float64)
            We = W - s[0] * (V @ (V.T @ W))  # the edited weight, FP64
            x = load(args.dump, tag, "x", W.shape[1])
            y, yp = load(args.dump, tag, "y", D), load(args.dump, tag, "yp", D)
            ref, ref_edit = x @ W.T, x @ We.T
            scale = ref.norm(dim=1).clamp_min(1e-30)
            floor = ((y - ref).norm(dim=1) / scale).max().item()
            err = ((yp - ref_edit).norm(dim=1) / scale).max().item()
            kept = ((yp @ V).norm() / (y @ V).norm()).item()
            worst = max(worst, err)
            checked += 1
            print(f"layer {i:2} {kind:4}: engine edited vs W'x rel {err:.2e}, engine base vs Wx rel {floor:.2e} (floor), "
                  f"component along V kept {kept:.2e} (1 - s = {1 - s[0].item():.4f}), rows {y.shape[0]}")
    print(f"{checked} writers; worst edited relative error {worst:.2e}")


if __name__ == "__main__":
    main()
