#!/usr/bin/env python3
"""Compare oracle.distributions/1 files (Mistral 5 reference modes, the vLLM fork, an engine) position by position,
and optionally per-block stream dumps.

For every pair: top-1 agreement, the first position whose top-1 differs, the log-probability difference of the
sequence token (max, mean, and at the worst position), and a top-k KL estimate (over the union of both top-k
lists, each side's missing entries taken at its own k-th log-probability). Positions are split into prompt and
completion (prompt_len from the meta).

    python -I tools/ref/mistral5_compare.py out/mistral5/oracle/fork/code/fork out/mistral5/ref/code-A [...]
    python -I tools/ref/mistral5_compare.py --streams DIR_A DIR_B   # streams-NN.npy of two runs
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np


def load(stem, *, strict=False):
    stem = pathlib.Path(stem)
    if stem.suffix in (".bin", ".json"):
        stem = stem.with_suffix("")
    meta = json.loads(stem.with_suffix(".json").read_text())
    P, K = meta["positions"], meta["top_k"]
    raw = stem.with_suffix(".bin").read_bytes()
    if strict:
        if meta["format"] != "oracle.distributions/1" or meta["mode"] != "teacher_forced":
            raise ValueError(f"{stem}: expected teacher-forced oracle.distributions/1")
        if not 1 <= meta["prompt_len"] <= P or K < 1 or len(raw) != 8 * P * (1 + K):
            raise ValueError(f"{stem}: invalid dimensions or file size for {P} positions and top-{K}")
    lse = np.frombuffer(raw, "<f4", P, 0).astype(np.float64)
    tgt = np.frombuffer(raw, "<f4", P, 4 * P).astype(np.float64)
    ids = np.frombuffer(raw, "<i4", P * K, 8 * P).reshape(P, K)
    vals = np.frombuffer(raw, "<f4", P * K, 8 * P + 4 * P * K).reshape(P, K).astype(np.float64)
    if strict:
        if not all(np.isfinite(x).all() for x in (lse, tgt, vals)):
            raise ValueError(f"{stem}: non-finite score")
        if (ids < 0).any() or (np.diff(np.sort(ids), axis=1) == 0).any():
            raise ValueError(f"{stem}: invalid ranked token ids")
        if (vals[:, 0] > lse).any() or (np.diff(vals, axis=1) > 0).any():
            raise ValueError(f"{stem}: inconsistent top logits")
    return {"meta": meta, "P": P, "K": K, "tlp": tgt - lse, "ids": ids, "lp": vals - lse[:, None], "name": str(stem)}


def topk_kl(a_ids, a_lp, b_ids, b_lp):
    """KL(a || b) over the union of both top-k lists, a missing entry taken at that side's smallest value."""
    da = dict(zip(a_ids.tolist(), a_lp.tolist()))
    db = dict(zip(b_ids.tolist(), b_lp.tolist()))
    fa = min(v for v in da.values() if v > -math.inf)
    fb = min(v for v in db.values() if v > -math.inf)
    kl = 0.0
    for t in set(da) | set(db):
        if t < 0:
            continue
        pa = da.get(t, fa)
        pb = db.get(t, fb)
        kl += math.exp(pa) * (pa - pb)
    return kl


def compare(a, b, top=5, *, completion_only=False):
    P = min(a["P"], b["P"])
    pl = a["meta"].get("prompt_len") or b["meta"].get("prompt_len") or 0
    first = first_c = None
    rows = []
    for p in range(max(0, pl - 1) if completion_only else 0, P):
        same = a["ids"][p, 0] == b["ids"][p, 0]
        # A tie in either top-2 makes the order arbitrary: count it as agreement when the other side's
        # top-1 is within 1e-3 of the top.
        if not same:
            la = dict(zip(a["ids"][p].tolist(), a["lp"][p].tolist()))
            lb = dict(zip(b["ids"][p].tolist(), b["lp"][p].tolist()))
            near = (la.get(int(b["ids"][p, 0]), -1e9) >= a["lp"][p, 0] - 1e-3 or
                    lb.get(int(a["ids"][p, 0]), -1e9) >= b["lp"][p, 0] - 1e-3)
        else:
            near = True
        if not near and first is None:
            first = p
        if not near and first_c is None and p >= pl - 1:
            first_c = p
        d = a["tlp"][p] - b["tlp"][p]
        kl = topk_kl(a["ids"][p], a["lp"][p], b["ids"][p], b["lp"][p])
        rows.append((p, same, near, d, kl))
    out = {}
    for part, sel in (("prompt", [r for r in rows if r[0] < pl - 1]), ("completion", [r for r in rows if r[0] >= pl - 1]),
                      ("all", rows)):
        if not sel:
            continue
        d = np.array([r[3] for r in sel])
        kl = np.array([r[4] for r in sel])
        worst = sel[int(np.argmax(np.abs(d)))]
        out[part] = {"positions": len(sel), "top1_agree": float(np.mean([r[1] for r in sel])),
                     "top1_agree_ties": float(np.mean([r[2] for r in sel])),
                     "max_abs_dlogprob": float(np.max(np.abs(d))), "mean_abs_dlogprob": float(np.mean(np.abs(d))),
                     "mean_dlogprob": float(np.mean(d)), "worst_position": worst[0],
                     "mean_kl": float(np.mean(kl)), "max_kl": float(np.max(kl)),
                     "nll_a": float(-np.mean([a["tlp"][r[0]] for r in sel])),
                     "nll_b": float(-np.mean([b["tlp"][r[0]] for r in sel]))}
    out["first_divergence"] = first
    out["first_completion_divergence"] = first_c
    out["worst"] = sorted(rows, key=lambda r: -abs(r[3]))[:top]
    return out


def compare_streams(da, db):
    da, db = pathlib.Path(da), pathlib.Path(db)
    for fa in sorted(da.glob("streams-*.npy")):
        fb = db / fa.name
        if not fb.exists():
            continue
        x, y = np.load(fa).astype(np.float64), np.load(fb).astype(np.float64)
        x, y = x.reshape(x.shape[0], -1), y.reshape(y.shape[0], -1)
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        rel = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)
        cos = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-30)
        print(f"{fa.stem}: rel L2 mean {rel.mean():.2e} max {rel.max():.2e} (pos {int(rel.argmax())}), "
              f"min cos {cos.min():.6f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="first is the baseline, each other is compared with it")
    ap.add_argument("--streams", nargs=2)
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    if args.streams:
        compare_streams(*args.streams)
    if len(args.files) < 2:
        return
    base = load(args.files[0])
    res = {}
    for f in args.files[1:]:
        o = load(f)
        r = compare(base, o)
        res[o["name"]] = r
        print(f"{o['name']} vs {base['name']}: first top-1 divergence at {r['first_divergence']}, "
              f"in the completion at {r['first_completion_divergence']}")
        for part in ("prompt", "completion", "all"):
            if part in r:
                s = r[part]
                print(f"  {part:10s} {s['positions']:6d} pos  top-1 {s['top1_agree']:.4f} "
                      f"(ties {s['top1_agree_ties']:.4f})  |dlp| mean {s['mean_abs_dlogprob']:.4f} "
                      f"max {s['max_abs_dlogprob']:.3f} @{s['worst_position']}  KL mean {s['mean_kl']:.2e} "
                      f"max {s['max_kl']:.2e}  NLL {s['nll_a']:.4f} vs {s['nll_b']:.4f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    sys.exit(main())
