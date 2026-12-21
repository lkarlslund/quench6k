#!/usr/bin/env python3
"""Muse Glimmer 1.5 gate: an engine's teacher-forced distributions against the precise reference B (muse_ref.py, the
mode matching the engine's MLP activations: B-static, B-dyn or B) and the vLLM oracle A (muse_oracle.py), on the
completion positions of each fixture. KL is the top-k estimate of mistral5_compare.py, KL(base || other); top-1
counts near-ties (within 1e-3) as agreement.

Policy `ref` (default; the bar "on par with the vLLM reference, not worse", measured against the precise reference):
- per fixture (P completion positions), engine vs B: mean KL <= A-vs-B KL x 1.1 (x 2 when P < 256), top-1 >= A-vs-B
  top-1 - ceil(P / 256) / P, |NLL(engine) - NLL(B)| <= max(|NLL(A) - NLL(B)|, 0.01);
- aggregate over the fixtures given (position-weighted): engine-vs-B KL <= A-vs-B KL, and with `--base DIR` (a fixed
  earlier engine build, never the previous candidate) KL <= the base's x (1 + --agg-margin), top-1 misses <= the
  base's + 2 sqrt(the base's), mean |dNLL| <= max(the base's, A's);
- engine vs A next to A's own run-to-run floor (A vs a second vLLM process, `--rerun`) is printed, advisory.
Policy `vllm` (no B): engine vs A per fixture within the floor (KL x (1 + --margin), x 2 when P < 256; top-1 >= floor
- ceil(P / 256) / P; |dNLL| <= max(1.5 |floor dNLL|, 0.01)) and the same aggregate against the floor.
Without --engine: the A floor, and with --ref the A-vs-B distances (what an engine must match), per fixture.

    python -I tools/ref/muse_gate.py --vllm out/muse/oracle/vllm --rerun out/muse/oracle/vllm-rerun \
        --ref out/muse/ref/B-static [--engine out/muse/engine [--base out/muse/engine-base]] [fixture ...]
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixtures", nargs="*", help="default: every fixture with a vllm.bin")
    ap.add_argument("--vllm", required=True, help="directory of <fixture>/vllm.{bin,json} (A)")
    ap.add_argument("--rerun", help="directory of <fixture>/vllm.{bin,json} from a second vLLM process")
    ap.add_argument("--ref", help="directory of <fixture>.{bin,json} from muse_ref.py (B)")
    ap.add_argument("--engine", help="directory of <fixture><suffix>.{bin,json}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--base", help="directory of a fixed earlier engine build's <fixture><suffix>.{bin,json}")
    ap.add_argument("--policy", choices=("ref", "vllm"), help="default: ref with --ref, else vllm")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--agg-margin", type=float, default=0.05)
    ap.add_argument("--json", help="write the per-fixture numbers here")
    args = ap.parse_args()
    policy = args.policy or ("ref" if args.ref else "vllm")
    if policy == "ref" and not args.ref:
        raise SystemExit("policy ref needs --ref")
    root = pathlib.Path(args.vllm)
    fixtures = args.fixtures or sorted(p.name for p in root.iterdir() if (p / f"{STEM}.bin").exists())
    out, failed = {}, []
    agg = dict.fromkeys(("pos", "eb", "ab", "ea", "fl", "dn", "adn", "bkl", "bdn", "miss", "amiss", "fmiss", "bmiss"), 0.0)
    print(f"{'fixture':20s} {'pos':>5s} | {'A floor top1/KL/dNLL':>24s} | {'A vs B':>24s} | {'eng vs B':>24s} | "
          f"{'eng vs A':>24s} | verdict")
    for fx in fixtures:
        A = load(root / fx / STEM)
        row = {}
        floor = None
        if args.rerun and (pathlib.Path(args.rerun) / fx / f"{STEM}.bin").exists():
            floor = comp(A, load(pathlib.Path(args.rerun) / fx / STEM))
        elif (root / fx / f"{STEM}-rep1.bin").exists():
            floor = comp(A, load(root / fx / f"{STEM}-rep1"))
        B = load(pathlib.Path(args.ref) / fx) if args.ref else None
        ab = comp(B, A) if B else None
        eng = load(pathlib.Path(args.engine) / f"{fx}{args.suffix}") if args.engine else None
        eb = comp(B, eng) if (B and eng) else None
        ea = comp(A, eng) if eng else None
        P = (ea or ab or floor or {"positions": A["P"] - A["meta"]["prompt_len"] + 1})["positions"]
        row.update(floor=floor, A_vs_B=ab, engine_vs_B=eb, engine_vs_A=ea)
        verdict = ""
        if eng:
            slack = math.ceil(P / 256) / P
            if policy == "ref":
                checks = {
                    "eng-B KL": eb["mean_kl"] <= ab["mean_kl"] * (1.1 if P >= 256 else 2.0),
                    "eng-B top1": eb["top1_agree_ties"] >= ab["top1_agree_ties"] - slack - 1e-9,
                    "NLL drift": abs(dnll(eb)) <= max(abs(dnll(ab)), 0.01),
                }
            elif floor:
                checks = {
                    "eng-A KL": ea["mean_kl"] <= floor["mean_kl"] * (1 + args.margin if P >= 256 else 2.0),
                    "eng-A top1": ea["top1_agree_ties"] >= floor["top1_agree_ties"] - slack - 1e-9,
                    "NLL drift": abs(dnll(ea)) <= max(abs(dnll(floor)) * 1.5, 0.01),
                }
            else:
                checks = {"floor measured": False}
            ok = all(checks.values())
            failed += [] if ok else [fx]
            verdict = "PASS" if ok else "FAIL: " + ", ".join(k for k, v in checks.items() if not v)
            row["checks"], row["pass"] = checks, ok
            agg["pos"] += P
            agg["ea"] += ea["mean_kl"] * P
            agg["miss"] += round((1 - (eb or ea)["top1_agree_ties"]) * P)
            if eb:
                agg["eb"] += eb["mean_kl"] * P
                agg["ab"] += ab["mean_kl"] * P
                agg["dn"] += abs(dnll(eb)) * P
                agg["adn"] += abs(dnll(ab)) * P
            if floor:
                agg["fl"] += floor["mean_kl"] * P
                agg["fmiss"] += round((1 - floor["top1_agree_ties"]) * P)
            if args.base:
                be = load(pathlib.Path(args.base) / f"{fx}{args.suffix}")
                bc = comp(B, be) if B else comp(A, be)
                agg["bkl"] += bc["mean_kl"] * P
                agg["bdn"] += abs(dnll(bc)) * P
                agg["bmiss"] += round((1 - bc["top1_agree_ties"]) * P)
        print(f"{fx:20s} {P:5d} | {fmt(floor)} | {fmt(ab)} | {fmt(eb)} | {fmt(ea)} | {verdict}")
        out[fx] = row
    agg_ok = True
    n = agg["pos"]
    if args.engine and n:
        res = {}
        if policy == "ref":
            res[f"eng-B KL {agg['eb'] / n:.3e} <= A-B KL {agg['ab'] / n:.3e}"] = agg["eb"] <= agg["ab"] + 1e-15
            if args.base:
                lim = agg["bmiss"] + 2 * math.sqrt(agg["bmiss"])
                res[f"eng-B KL <= base {agg['bkl'] / n:.3e} x {1 + args.agg_margin}"] = \
                    agg["eb"] <= agg["bkl"] * (1 + args.agg_margin)
                res[f"top-1 misses {agg['miss']:.0f} <= {lim:.1f} (base {agg['bmiss']:.0f})"] = agg["miss"] <= lim
                res[f"mean |dNLL| {agg['dn'] / n:.4f} <= max(base {agg['bdn'] / n:.4f}, A {agg['adn'] / n:.4f})"] = \
                    agg["dn"] <= max(agg["bdn"], agg["adn"]) + 1e-12
        elif agg["fl"]:
            lim = agg["fmiss"] + 2 * math.sqrt(agg["fmiss"])
            res[f"eng-A KL {agg['ea'] / n:.3e} <= floor {agg['fl'] / n:.3e} x {1 + args.margin}"] = \
                agg["ea"] <= agg["fl"] * (1 + args.margin)
            res[f"top-1 misses {agg['miss']:.0f} <= {lim:.1f} (floor {agg['fmiss']:.0f})"] = agg["miss"] <= lim
        for k, v in res.items():
            print(f"aggregate over {n:.0f} positions: {k}: {'PASS' if v else 'FAIL'}")
        agg_ok = all(res.values())
        print(f"{len(fixtures) - len(failed)}/{len(fixtures)} fixtures pass (policy {policy})" +
              (f"; failed: {' '.join(failed)}" if failed else ""))
    else:
        for key, label in (("floor", "A floor (vLLM vs vLLM)"), ("A_vs_B", "A vs B")):
            rows = [r[key] for r in out.values() if r.get(key)]
            if rows:
                m = sum(r["positions"] for r in rows)
                kl = sum(r["mean_kl"] * r["positions"] for r in rows) / m
                t1 = sum(r["top1_agree_ties"] * r["positions"] for r in rows) / m
                dn = sum(abs(dnll(r)) * r["positions"] for r in rows) / m
                miss = sum(round((1 - r["top1_agree_ties"]) * r["positions"]) for r in rows)
                print(f"{label} over {m} completion positions: KL {kl:.3e}, top-1 {t1:.4f} ({miss} misses), "
                      f"mean |dNLL| {dn:.4f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 1 if failed or not agg_ok else 0


if __name__ == "__main__":
    sys.exit(main())
