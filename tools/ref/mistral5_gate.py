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
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mistral5_compare import compare, load  # noqa: E402


def comp(base, other):
    r = compare(base, other)
    return r.get("completion")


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
    args = ap.parse_args()
    out, failed = {}, []
    hdr = (f"{'fixture':16s} {'pos':>5s} | {'eng-B top1':>10s} {'KL':>8s} | {'eng-fork top1':>13s} {'KL':>8s} | "
           f"{'B-fork top1':>11s} {'KL':>8s} | {'floor top1':>10s} {'KL':>8s} | {'dNLL':>7s} | verdict")
    print(hdr)
    for fx in args.fixtures:
        eng = load(pathlib.Path(args.engine) / f"{fx}{args.suffix}")
        b = load(pathlib.Path(args.ref) / f"{fx}-B")
        fk = load(pathlib.Path(args.fork) / fx / "fork")
        eb, ef, bf = comp(b, eng), comp(fk, eng), comp(fk, b)
        emb_src = ""
        if args.fork_embeds and (pathlib.Path(args.fork_embeds) / f"{fx}.bin").exists():
            ef, emb_src = comp(fk, load(pathlib.Path(args.fork_embeds) / fx)), ", fork embeds"
        floor, floor_src = None, "B-fork"
        if args.rerun:
            for name in ("fork", "fork-rep1"):
                p = pathlib.Path(args.rerun) / fx / name
                if p.with_suffix(".bin").exists() and p.resolve() != (pathlib.Path(args.fork) / fx / "fork").resolve():
                    floor, floor_src = comp(fk, load(p)), "fork-fork"
                    break
        if floor is None:
            floor = bf
        m = 1 + args.margin
        slack = 1.0 / floor["positions"] if 0 < floor["positions"] <= args.few else 0.0
        checks = {
            "eng-B KL": eb["mean_kl"] <= floor["mean_kl"] * m,
            "eng-B top1": eb["top1_agree_ties"] >= floor["top1_agree_ties"] - slack - 1e-9,
            "eng-fork KL": ef["mean_kl"] <= max(floor["mean_kl"], bf["mean_kl"]) * m,
            "eng-fork top1": ef["top1_agree_ties"] >= min(floor["top1_agree_ties"], bf["top1_agree_ties"]) - slack - 1e-9,
            "NLL drift": abs(eb["nll_b"] - eb["nll_a"]) <= max(abs(bf["nll_b"] - bf["nll_a"]), 0.005) * 1.5,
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
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
