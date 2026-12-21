#!/usr/bin/env python3
"""Mistral 5 gate: an engine's teacher-forced distributions against reference mode B and the vLLM fork, on the
completion positions of each fixture, with the fork's own run-to-run spread as the noise floor.

Per fixture (completion positions only; KL is the top-k estimate of mistral5_compare.py, KL(base || other)):
- floor: fork vs fork (a second fork process `--rerun DIR/<fixture>/fork`, else a repeat in one process
  `fork-rep1`) where measured,
  otherwise mode B vs the fork (the precise reference's own distance to the fork);
- engine vs B: mean KL <= floor KL x (1 + margin) and top-1 >= floor top-1;
- engine vs fork: mean KL <= max(floor KL, B-vs-fork KL) x (1 + margin) and top-1 >= min(floor, B-vs-fork) top-1;
- no NLL drift: |NLL(engine) - NLL(B)| <= max(|NLL(fork) - NLL(B)|, 0.005) x 1.5.

Policy `--policy ref` (the reference as the bar: the engine against the precise mode B no worse than the fork):
- per fixture, engine vs B: mean KL <= B-vs-fork KL x 1.1 (x 2 on fixtures with fewer than 256 completion
  positions), top-1 >= B-vs-fork top-1 less one position per 256 positions (at least one), and
  |NLL(engine) - NLL(B)| <= max(|NLL(fork) - NLL(B)|, 0.01);
- with `--base DIR` (a base build's scores), over all the fixtures given: position-weighted engine-vs-B mean KL <=
  the base's x (1 + --agg-margin, default 0.05); top-1 misses against B (positions whose top-1 differs, ties
  excepted) <= the base's + 2 sqrt(the base's); position-weighted mean |dNLL| <= max(the base's, the fork's).
  The base is a fixed build (for Mistral 5 the first deployed one), never the previous candidate: bounds that
  moved with each accepted build would let small losses add up;
- engine vs fork and the floor are printed but advisory.
Why these bounds: builds of equal precision (the same formats; summation orders that differ, several of them more
precise against FP64) move single fixtures far more than their totals. Measured over five such builds: long-100k
(82 positions) engine-vs-B KL 1.05e-3 .. 2.58e-3, prose dNLL -0.001 .. +0.009, code (768 positions) top-1
0.9883 .. 0.9922, while the position-weighted KL over all fourteen fixtures stayed within 2.03e-3 .. 2.13e-3. The
top-1 misses against B of two such builds (100 and 109) shared only 54 positions, with the same margins in B, so
their count varies about as a Poisson count does (hence 2 sqrt). With
the per-fixture bounds at the fork's own distances (x 1.1, one top-1 position below 256 positions, NLL x 1.5), each
such build failed 0 to 2 fixtures at random; the per-fixture bounds now catch gross regressions and the aggregate
checks carry the precision bar.
The default policy (`fork`) keeps the checks below for comparisons with earlier runs.

Top-1 slack: where the floor is measured on few completion positions (<= --few, default 256), one position of a
fixture is a large step in its top-1 rate, and a single near-tie that flips between runs decides the check. There
the top-1 checks allow one position (1 / positions) below the floor; longer fixtures get no slack.

Images (--fork-embeds): the fork runs its vision tower in BF16, about 1e-1 relative error from an FP64 tower against
about 1e-5 for the engine's, so engine vs fork on an image fixture mostly measures the fork's tower (mode B, an FP32
tower, misses the same floor). For a fixture with an engine run in DIR/<fixture>.{bin,json}, scored with the fork's own
image embeddings (`quench6k mistral5 score --image-embeds`), the engine-vs-fork checks use that run: they test the
text path with images against the fork. The engine-vs-B checks and the NLL check always use the engine's own
embeddings. The tower itself is checked against FP64 by the vision tests, not here.

    python -I tools/ref/mistral5_gate.py --engine out/mistral5/engine --ref out/mistral5/ref \
        --fork out/mistral5/oracle/fork --rerun out/mistral5/oracle/fork-rerun capital-short code ...
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mistral5_compare  # noqa: E402


def load(stem, sequence=None):
    a = mistral5_compare.load(stem, strict=True)
    if sequence is not None:
        targets = np.asarray(sequence["tokens"][1:])
        if a["P"] != len(targets) or a["meta"]["prompt_len"] != sequence["prompt_len"]:
            raise ValueError(f"{stem}: scores do not cover the fixture")
        ranked = a["ids"] == targets[:, None]
        i, j = np.nonzero(ranked)
        if (a["lp"][i, j] != a["tlp"][i]).any() or ((~ranked.any(axis=1)) & (a["tlp"] > a["lp"][:, -1])).any():
            raise ValueError(f"{stem}: target logit disagrees with ranking")
    return a


def comp(base, other):
    # The diagnostic comparator permits a common prefix. A gate must score every completion position.
    for key in ("positions", "prompt_len", "top_k"):
        if base["meta"][key] != other["meta"][key]:
            raise ValueError(f"{base['name']} vs {other['name']}: {key} mismatch")
    return mistral5_compare.compare(base, other, completion_only=True)["completion"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixtures", nargs="+")
    ap.add_argument("--engine", required=True, help="directory of <fixture>.{bin,json}")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--ref", required=True, help="directory of <fixture>-B.{bin,json}")
    ap.add_argument("--fork", required=True, help="directory of <fixture>/fork.{bin,json}")
    ap.add_argument("--rerun", help="directory of <fixture>/fork-rep1 or fork (a second fork process)")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--few", type=int, default=256, help="floors on at most this many positions get one position of top-1 slack")
    ap.add_argument("--fork-embeds", help="directory of <fixture>.{bin,json}: engine runs on the fork's image embeddings")
    ap.add_argument("--json", help="write the per-fixture numbers here")
    ap.add_argument("--policy", choices=("fork", "ref"), default="fork", help="fork: the floor and the fork bound the engine; ref: the fork's distance to B does")
    ap.add_argument("--base", help="policy ref: directory of an earlier engine's <fixture>.{bin,json} for the aggregate check")
    ap.add_argument("--agg-margin", type=float, default=0.05)
    args = ap.parse_args()
    out, failed = {}, []
    agg = dict.fromkeys(("kl", "top1", "dnll", "fork_dnll", "base_kl", "base_dnll", "miss", "base_miss"), 0.0)
    agg["pos"] = 0
    hdr = (f"{'fixture':16s} {'pos':>5s} | {'eng-B top1':>10s} {'KL':>8s} | {'eng-fork top1':>13s} {'KL':>8s} | "
           f"{'B-fork top1':>11s} {'KL':>8s} | {'floor top1':>10s} {'KL':>8s} | {'dNLL':>7s} | verdict")
    print(hdr)
    for fx in args.fixtures:
        seq_file = pathlib.Path(args.fork) / fx / "sequence.json"
        seq = json.loads(seq_file.read_text()) if seq_file.exists() else None
        eng = load(pathlib.Path(args.engine) / f"{fx}{args.suffix}", seq)
        b = load(pathlib.Path(args.ref) / f"{fx}-B", seq)
        fk = load(pathlib.Path(args.fork) / fx / "fork", seq)
        eb, ef, bf = comp(b, eng), comp(fk, eng), comp(fk, b)
        emb_src = ""
        if args.fork_embeds and (pathlib.Path(args.fork_embeds) / f"{fx}.bin").exists():
            ef, emb_src = comp(fk, load(pathlib.Path(args.fork_embeds) / fx, seq)), ", fork embeds"
        floor, floor_src = None, "B-fork"
        if args.rerun:
            for name in ("fork", "fork-rep1"):
                p = pathlib.Path(args.rerun) / fx / name
                if p.with_suffix(".bin").exists() and p.resolve() != (pathlib.Path(args.fork) / fx / "fork").resolve():
                    floor, floor_src = comp(fk, load(p, seq)), "fork-fork"
                    break
        if floor is None:
            floor = bf
        m = 1 + args.margin
        slack = 1.0 / floor["positions"] if 0 < floor["positions"] <= args.few else 0.0
        nll_ok = abs(eb["nll_b"] - eb["nll_a"]) <= max(abs(bf["nll_b"] - bf["nll_a"]), 0.005) * 1.5
        if args.policy == "ref":
            pos = bf["positions"]
            slack = math.ceil(pos / 256) / pos if pos > 0 else 0.0
            checks = {
                "eng-B KL": eb["mean_kl"] <= bf["mean_kl"] * (1.1 if pos >= 256 else 2.0),
                "eng-B top1": eb["top1_agree_ties"] >= bf["top1_agree_ties"] - slack - 1e-9,
                "NLL drift": abs(eb["nll_b"] - eb["nll_a"]) <= max(abs(bf["nll_b"] - bf["nll_a"]), 0.01),
            }
            w = eb["positions"]
            agg["pos"] += w
            agg["kl"] += eb["mean_kl"] * w
            agg["top1"] += eb["top1_agree_ties"] * w
            agg["miss"] += round((1 - eb["top1_agree_ties"]) * w)
            agg["dnll"] += abs(eb["nll_b"] - eb["nll_a"]) * w
            agg["fork_dnll"] += abs(bf["nll_b"] - bf["nll_a"]) * w
            if args.base:
                be = comp(b, load(pathlib.Path(args.base) / f"{fx}{args.suffix}", seq))
                agg["base_kl"] += be["mean_kl"] * w
                agg["base_miss"] += round((1 - be["top1_agree_ties"]) * w)
                agg["base_dnll"] += abs(be["nll_b"] - be["nll_a"]) * w
        else:
            checks = {
                "eng-B KL": eb["mean_kl"] <= floor["mean_kl"] * m,
                "eng-B top1": eb["top1_agree_ties"] >= floor["top1_agree_ties"] - slack - 1e-9,
                "eng-fork KL": ef["mean_kl"] <= max(floor["mean_kl"], bf["mean_kl"]) * m,
                "eng-fork top1": ef["top1_agree_ties"] >= min(floor["top1_agree_ties"], bf["top1_agree_ties"]) - slack - 1e-9,
                "NLL drift": nll_ok,
            }
        ok = all(checks.values())
        if not ok:
            failed.append(fx)
        print(f"{fx:16s} {eb['positions']:5d} | {eb['top1_agree_ties']:10.4f} {eb['mean_kl']:8.2e} | "
              f"{ef['top1_agree_ties']:13.4f} {ef['mean_kl']:8.2e} | {bf['top1_agree_ties']:11.4f} {bf['mean_kl']:8.2e} | "
              f"{floor['top1_agree_ties']:10.4f} {floor['mean_kl']:8.2e} | {eb['nll_b'] - eb['nll_a']:+7.4f} | "
              f"{'PASS' if ok else 'FAIL: ' + ', '.join(k for k, v in checks.items() if not v)} ({floor_src}{emb_src})")
        out[fx] = {"engine_vs_B": eb, "engine_vs_fork": ef, "B_vs_fork": bf, "floor": floor, "floor_source": floor_src,
                   "top1_slack": slack, "fork_embeds": bool(emb_src), "checks": checks, "pass": ok}
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"{len(args.fixtures) - len(failed)}/{len(args.fixtures)} pass" + (f"; failed: {' '.join(failed)}" if failed else ""))
    agg_ok = True
    if args.policy == "ref" and agg["pos"]:
        n = agg["pos"]
        kl, t1, dn, fdn = agg["kl"] / n, agg["top1"] / n, agg["dnll"] / n, agg["fork_dnll"] / n
        print(f"aggregate over {n} positions: eng-B KL {kl:.3e}, top-1 {t1:.4f} ({agg['miss']:.0f} misses), mean |dNLL| {dn:.4f} (fork {fdn:.4f})")
        if args.base:
            bk, bm, bd = agg["base_kl"] / n, agg["base_miss"], agg["base_dnll"] / n
            lim = bm + 2 * math.sqrt(bm)
            aggs = {
                f"KL <= {bk * (1 + args.agg_margin):.3e} (base {bk:.3e})": kl <= bk * (1 + args.agg_margin),
                f"top-1 misses <= {lim:.1f} (base {bm:.0f})": agg["miss"] <= lim,
                f"mean |dNLL| <= {max(bd, fdn):.4f} (base {bd:.4f})": dn <= max(bd, fdn) + 1e-12,
            }
            for k, v in aggs.items():
                print(f"aggregate {k}: {'PASS' if v else 'FAIL'}")
            agg_ok = all(aggs.values())
    return 1 if failed or not agg_ok else 0


if __name__ == "__main__":
    sys.exit(main())
