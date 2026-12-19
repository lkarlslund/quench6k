#!/usr/bin/env python3
"""Writes the Mistral 5 draft vocabulary (crates/engine/src/mistral5/draft-vocab.bin): token ids ranked by how
often they occur in text corpora, cut into tiers.

    mistral5_draft_vocab.py --tekken MODEL/tekken.json --out draft-vocab.bin \
        --group code 1.0 rust.txt python.txt --group danish 1.0 da-wiki.txt ...

Each group's counts are normalized to frequencies and weighted; a token's score is the weighted sum. The special
ids (below the tokenizer's special count) are always in. Tokens that no corpus has fill the last tiers in
tokenizer rank order. Use public or self-generated text only.

File: b"M5DV", u32 vocabulary, u32 specials, u32 tiers, then per tier u32 count and its ids ascending as LEB128
deltas (the first from 0). Tier k ends at (k + 1) * --tier rows in all.
"""
import argparse
import base64
import json
import struct

import numpy as np
import tiktoken


def encoder(path):
    t = json.load(open(path))
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in t["vocab"]}
    enc = tiktoken.Encoding(name="tekken", pat_str=t["config"]["pattern"], mergeable_ranks=ranks, special_tokens={})
    return enc, t["config"]["default_num_special_tokens"], t["config"]["default_vocab_size"]


def counts(enc, specials, vocab, files):
    c = np.zeros(vocab, np.int64)
    for f in files:
        text = open(f, encoding="utf-8", errors="replace").read()
        for i in range(0, len(text), 1 << 21):
            ids = np.asarray(enc.encode_ordinary(text[i : i + (1 << 21)]), np.int64) + specials
            c += np.bincount(ids, minlength=vocab)
    return c


def leb128(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", type=int, default=8192)
    ap.add_argument("--rows", type=int, default=65536, help="rows of the last tier")
    ap.add_argument("--group", nargs="+", action="append", metavar=("NAME WEIGHT", "FILE"), required=True)
    a = ap.parse_args()
    enc, specials, vocab = encoder(a.tekken)
    score = np.zeros(vocab)
    for g in a.group:
        name, weight, files = g[0], float(g[1]), g[2:]
        c = counts(enc, specials, vocab, files).astype(float)
        print(f"{name}: {int(c.sum())} tokens, {(c > 0).sum()} distinct, weight {weight}")
        if c.sum() > 0:
            score += weight * c / c.sum()
    score[:specials] = 0
    # Highest score first; ties (and unseen tokens) in tokenizer rank order.
    order = np.lexsort((np.arange(vocab), -score))
    order = order[order >= specials][: a.rows - specials]
    print(f"{(score > 0).sum()} tokens seen; the last tier's lowest score {score[order[-1]]:.3g}")
    out = bytearray(b"M5DV" + struct.pack("<III", vocab, specials, a.rows // a.tier))
    at = 0
    for end in range(a.tier, a.rows + 1, a.tier):
        ids = sorted(int(x) for x in order[at : end - specials])
        at = end - specials
        out += struct.pack("<I", len(ids))
        prev = 0
        for x in ids:
            out += leb128(x - prev)
            prev = x
    open(a.out, "wb").write(out)
    print(f"{a.out}: {len(out)} bytes")


if __name__ == "__main__":
    main()
