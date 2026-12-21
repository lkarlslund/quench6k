#!/usr/bin/env python3
"""Muse Glimmer 1.5 gate: an engine's teacher-forced distributions against the precise reference B (muse_ref.py
--mode B: dequantized NVFP4 weights, FP32, no activation quantization) and the vLLM oracle A (muse_oracle.py), on the
completion positions of each fixture. KL is the top-k estimate of mistral5_compare.py, KL(base || other); top-1
counts near-ties (within 1e-3) as agreement; dNLL is the other side's completion NLL minus the base's.

Why B and why these margins: the package's MLPs are W4A4 with static activation scales, and rounding activations to
E2M1 magnifies any difference in the inputs (BF16 vs FP32 residuals, another GEMM order), so every implementation of
the same rule is its own draw of rounding noise around the unquantized model. Measured on these fixtures: A vs B and
B-static (muse_ref's FP32 static-W4A4 rule) vs B are both 1.33e-2; A vs B-static, two draws, is 2.07e-2, the same as
vLLM's own decode against its teacher-forced pass of the same tokens. Distances between two draws are noise: the
gate measures each implementation against the smooth centre B, with A's distance to B as the bar, and per fixture
allows the spread between draws (short fixtures vary most).

Policy `ref` (default with --ref; the bar "on par with the vLLM reference, not worse"), R = A vs B, X = engine vs B:
- per fixture (P completion positions): X KL <= R KL x 2 (x 4 when P < 256); X top-1 misses <= R misses
  + 3 sqrt(R misses) + 2; X dNLL <= 2 max(R dNLL, 0) + max(0.02, 0.3 / sqrt(P));
- aggregate (position-weighted over the fixtures given): X KL <= R KL x (1 + --agg-margin), misses <= R misses
  + 2 sqrt(R misses), X dNLL <= max(R dNLL, 0) + 0.003 (completion NLL at most vLLM's); with `--base DIR` (a fixed
  earlier engine build, never the previous candidate) also X KL <= the base's x (1 + --agg-margin), misses <= the
  base's + 2 sqrt(the base's), dNLL <= the base's + 0.003.
Policy `a16` (a debug run of the engine without activation quantization, W4A16 MLPs, against B): the same rules
with R = vLLM's W4A16-MLP variant (`--a16 DIR`, muse_oracle.py on a copy of the package whose MLPs declare
W4A16_NVFP4) vs B. Without the rounding noise the two agree to BF16 precision (KL 4.0e-4 here), so this catches
errors that hide inside the W4A4 noise (a wrong final-norm form moves KL vs B by only ~2e-2).
Policy `vllm` (no B): the same rules with X = engine vs A and R = vLLM's decode vs its teacher-forced pass
(chat.json's generation-time top-20; two draws on each side), dNLL bounds on |R dNLL|.
The process floor (A vs a second vLLM process teacher-forcing the same tokens, `--rerun`) is printed: it only says
how reproducible one vLLM build is, it is not a bar. Without --engine: the floor, vLLM's decode vs teacher-forced,
and with --ref the A-vs-B distances, per fixture and in total.

    python -I tools/ref/muse_gate.py --vllm out/muse/oracle/vllm --rerun out/muse/oracle/vllm-rerun \
        --ref out/muse/ref/B [--engine out/muse/engine [--base out/muse/engine-base]] [fixture ...]
"""
import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mistral5_compare  # noqa: E402

STEM = "vllm"


def load(stem):
    return mistral5_compare.load(stem, strict=True)


def comp(base, other):
    # A gate scores every completion position: both sides must cover the same sequence.
    for key in ("positions", "prompt_len", "top_k"):
        if base["meta"][key] != other["meta"][key]:
            raise ValueError(f"{base['name']} vs {other['name']}: {key} mismatch")
    return mistral5_compare.compare(base, other, completion_only=True)["completion"]


def dnll(c):
    return c["nll_b"] - c["nll_a"]


def fmt(c):
    return f"{c['top1_agree_ties']:7.4f} {c['mean_kl']:8.2e} {dnll(c):+7.4f}" if c else f"{'-':>7s} {'-':>8s} {'-':>7s}"


def decode_vs_teacher(root, fx, A):
    """vLLM's generation-time top-20 (chat.json) against its teacher-forced distribution of the same tokens."""
    path = root / fx / "chat.json"
    gen = json.loads(path.read_text()).get("generated") if path.exists() else None
    if not gen:
        return None
    first = A["meta"]["prompt_len"] - 1
    kl = top = dn = 0.0
    for i, g in enumerate(gen):
        p = first + i
        ids, vals = A["ids"][p].tolist(), A["lp"][p].tolist()
        tf = dict(zip(ids, vals))
        dec = {int(t): lp for t, lp in g["top"]}
        kl += sum(math.exp(tf[t]) * (tf[t] - dec[t]) for t in tf.keys() & dec.keys())
        top += ids[0] == g["top"][0][0] or abs(vals[0] - tf.get(g["top"][0][0], -1e9)) < 1e-3
        dn += g["logprob"] - float(A["tlp"][p])
    n = len(gen)
    return {"positions": n, "mean_kl": kl / n, "top1_agree_ties": top / n, "nll_a": 0.0, "nll_b": -dn / n}


def misses(c):
    return round((1 - c["top1_agree_ties"]) * c["positions"])


def checks_for(X, R, P, policy):
    rd = abs(dnll(R)) if policy == "vllm" else max(dnll(R), 0.0)
    rm = misses(R)
    return {
        "KL": X["mean_kl"] <= R["mean_kl"] * (2.0 if P >= 256 else 4.0) + 1e-12,
        "top-1": misses(X) <= rm + 3 * math.sqrt(rm) + 2,
        "NLL": dnll(X) <= 2 * rd + max(0.02, 0.3 / math.sqrt(P)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixtures", nargs="*", help="default: every fixture with a vllm.bin")
    ap.add_argument("--vllm", required=True, help="directory of <fixture>/vllm.{bin,json} and chat.json (A)")
    ap.add_argument("--rerun", help="directory of <fixture>/vllm.{bin,json} from a second vLLM process")
    ap.add_argument("--ref", help="directory of <fixture>.{bin,json} from muse_ref.py --mode B")
    ap.add_argument("--engine", help="directory of <fixture><suffix>.{bin,json}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--base", help="directory of a fixed earlier engine build's <fixture><suffix>.{bin,json}")
    ap.add_argument("--a16", help="directory of <fixture>/vllm.{bin,json} from vLLM's W4A16-MLP variant")
    ap.add_argument("--policy", choices=("ref", "a16", "vllm"),
                    help="default: a16 with --a16 and --ref, ref with --ref, else vllm")
    ap.add_argument("--agg-margin", type=float, default=0.15)
    ap.add_argument("--json", help="write the per-fixture numbers here")
    args = ap.parse_args()
    policy = args.policy or (("a16" if args.a16 else "ref") if args.ref else "vllm")
    if policy in ("ref", "a16") and not args.ref:
        raise SystemExit(f"policy {policy} needs --ref")
    if policy == "a16" and not args.a16:
        raise SystemExit("policy a16 needs --a16")
    root = pathlib.Path(args.vllm)
    fixtures = args.fixtures or sorted(p.name for p in root.iterdir() if (p / f"{STEM}.bin").exists())
    out, failed = {}, []
    agg = {k: 0.0 for k in ("pos", "xkl", "rkl", "xdn", "rdn", "xm", "rm", "bkl", "bdn", "bm")}
    print(f"{'fixture':20s} {'pos':>5s} | {'A floor top1/KL/dNLL':>24s} | {'A decode vs A':>24s} | {'A vs B':>24s} | "
          f"{'eng vs B':>24s} | {'eng vs A':>24s} | verdict")
    for fx in fixtures:
        A = load(root / fx / STEM)
        floor = None
        if args.rerun and (pathlib.Path(args.rerun) / fx / f"{STEM}.bin").exists():
            floor = comp(A, load(pathlib.Path(args.rerun) / fx / STEM))
        dec = decode_vs_teacher(root, fx, A)
        B = load(pathlib.Path(args.ref) / fx) if args.ref else None
        ab = comp(B, A) if B else None
        a16 = comp(B, load(pathlib.Path(args.a16) / fx / STEM)) if (B and args.a16) else None
        eng = load(pathlib.Path(args.engine) / f"{fx}{args.suffix}") if args.engine else None
        eb = comp(B, eng) if (B and eng) else None
        ea = comp(A, eng) if eng else None
        P = (ea or ab or floor or {"positions": A["P"] - A["meta"]["prompt_len"] + 1})["positions"]
        row = dict(floor=floor, A_decode=dec, A_vs_B=ab, A16_vs_B=a16, engine_vs_B=eb, engine_vs_A=ea)
        verdict = ""
        if eng:
            X, R = {"ref": (eb, ab), "a16": (eb, a16), "vllm": (ea, dec)}[policy]
            if R is None:
                raise SystemExit(f"{fx}: policy vllm needs chat.json with generation-time logprobs")
            checks = checks_for(X, R, P, policy)
            ok = all(checks.values())
            failed += [] if ok else [fx]
            verdict = "PASS" if ok else "FAIL: " + ", ".join(k for k, v in checks.items() if not v)
            row["checks"], row["pass"] = checks, ok
            agg["pos"] += P
            agg["xkl"] += X["mean_kl"] * P
            agg["rkl"] += R["mean_kl"] * P
            agg["xdn"] += dnll(X) * P
            agg["rdn"] += dnll(R) * P
            agg["xm"] += misses(X)
            agg["rm"] += misses(R)
            if args.base:
                be = load(pathlib.Path(args.base) / f"{fx}{args.suffix}")
                bc = comp(A, be) if policy == "vllm" else comp(B, be)
                agg["bkl"] += bc["mean_kl"] * P
                agg["bdn"] += dnll(bc) * P
                agg["bm"] += misses(bc)
        print(f"{fx:20s} {P:5d} | {fmt(floor)} | {fmt(dec)} | {fmt(ab)} | {fmt(eb)} | {fmt(ea)} | {verdict}")
        out[fx] = row
    agg_ok = True
    n = agg["pos"]
    if args.engine and n:
        m = 1 + args.agg_margin
        rd = abs(agg["rdn"]) if policy == "vllm" else max(agg["rdn"], 0.0)
        lim = agg["rm"] + 2 * math.sqrt(agg["rm"])
        res = {
            f"KL {agg['xkl'] / n:.3e} <= R {agg['rkl'] / n:.3e} x {m}": agg["xkl"] <= agg["rkl"] * m,
            f"top-1 misses {agg['xm']:.0f} <= {lim:.1f} (R {agg['rm']:.0f})": agg["xm"] <= lim,
            f"dNLL {agg['xdn'] / n:+.4f} <= {rd / n + 0.003:+.4f}": agg["xdn"] / n <= rd / n + 0.003,
        }
        if args.base:
            blim = agg["bm"] + 2 * math.sqrt(agg["bm"])
            res[f"KL <= base {agg['bkl'] / n:.3e} x {m}"] = agg["xkl"] <= agg["bkl"] * m
            res[f"top-1 misses <= {blim:.1f} (base {agg['bm']:.0f})"] = agg["xm"] <= blim
            res[f"dNLL <= base {agg['bdn'] / n:+.4f} + 0.003"] = agg["xdn"] / n <= agg["bdn"] / n + 0.003
        for k, v in res.items():
            print(f"aggregate over {n:.0f} positions ({policy}): {k}: {'PASS' if v else 'FAIL'}")
        agg_ok = all(res.values())
        print(f"{len(fixtures) - len(failed)}/{len(fixtures)} fixtures pass (policy {policy})" +
              (f"; failed: {' '.join(failed)}" if failed else "") + f"; aggregate {'PASS' if agg_ok else 'FAIL'}")
    else:
        for key, label in (("floor", "A floor (vLLM vs vLLM)"), ("A_decode", "A decode vs A teacher-forced"),
                           ("A_vs_B", "A vs B"), ("A16_vs_B", "vLLM W4A16-MLP vs B")):
            rows = [r[key] for r in out.values() if r.get(key)]
            if rows:
                tot = sum(r["positions"] for r in rows)
                kl = sum(r["mean_kl"] * r["positions"] for r in rows) / tot
                t1 = sum(r["top1_agree_ties"] * r["positions"] for r in rows) / tot
                dn = sum(dnll(r) * r["positions"] for r in rows) / tot
                print(f"{label} over {tot} completion positions: KL {kl:.3e}, top-1 {t1:.4f} "
                      f"({sum(misses(r) for r in rows)} misses), dNLL {dn:+.4f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 1 if failed or not agg_ok else 0


if __name__ == "__main__":
    sys.exit(main())
