#!/usr/bin/env python3
"""Prefix-to-prefix (wait-k style) training data for the drafter.

From full sentence pairs (zh, en) we cut the source after g characters and
align the target proportionally: words (T(g'), T(g)] are the segment the
drafter should emit (g' = g - stride for half of the examples, otherwise a random
earlier cut incl. 0, so the model also learns to write long segments / whole
translations, which wait-k with a large k needs at the source end), T(g) = round(g / |zh| * |en|). The earlier
target words are given as forced context. When g = |zh| the example ends with
EOS (source complete).

Also writes held-out evaluation sets from newstest2018 that are disjoint from
the 1000-sentence sample used for the H1/reviser pilot.
"""
import argparse
import json
import os
import random

import pandas as pd

H1 = os.path.join(os.path.dirname(__file__), "..", "h1", "data", "wmt19")


def units(zh):
    return [c for c in zh if not c.isspace()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "data"))
    ap.add_argument("--n-pairs", type=int, default=60000)
    ap.add_argument("--cuts", type=int, default=2, help="prefix examples per pair")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump-zh", help="only write the selected training zh sentences (one per line) and exit")
    ap.add_argument("--kd", help="jsonl with {zh, en} teacher translations replacing the references")
    ap.add_argument("--train-name", default="train.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.outdir, exist_ok=True)

    # training pairs from WMT19 train shard 12, excluding sentences used for reviser data
    used = set(l.strip() for l in open(os.path.join(H1, "train12.sample6000.zh"), encoding="utf-8"))
    df = pd.read_parquet(os.path.join(H1, "zh-en", "train-00012-of-00013.parquet"))
    pairs = []
    for t in df.translation:
        zh, en = t["zh"].strip(), t["en"].strip()
        if zh in used or zh.isascii():
            continue
        n, m = len(units(zh)), len(en.split())
        if 10 <= n <= 80 and 4 <= m <= 60 and 0.3 <= m / n <= 1.5:
            pairs.append((zh, en))
    rng.shuffle(pairs)
    pairs = pairs[: a.n_pairs]
    if a.dump_zh:
        with open(a.dump_zh, "w", encoding="utf-8") as f:
            f.writelines(zh + "\n" for zh, _ in pairs)
        print(f"wrote {len(pairs)} zh to {a.dump_zh}")
        return
    if a.kd:
        kd = {}
        for l in open(a.kd, encoding="utf-8"):
            x = json.loads(l)
            if x["en"].strip():
                kd[x["zh"]] = x["en"].strip()
        n0 = len(pairs)
        pairs = [(zh, kd[zh]) for zh, _ in pairs if zh in kd and 0.3 <= len(kd[zh].split()) / len(units(zh)) <= 1.5]
        print(f"KD targets for {len(pairs)}/{n0} pairs")

    with open(os.path.join(a.outdir, a.train_name), "w", encoding="utf-8") as f:
        for zh, en in pairs:
            u, w = units(zh), en.split()
            n, m = len(u), len(w)
            cuts = set()
            if rng.random() < 0.3:
                cuts.add(n)  # make sure the model learns to finish
            while len(cuts) < a.cuts:
                cuts.add(rng.randint(min(4, n), n))
            for g in sorted(cuts):
                T = round(g / n * m) if g < n else m
                if rng.random() < 0.5:   # streaming-like: only the words for the last stride
                    Tp = round(max(0, g - a.stride) / n * m)
                else:                    # variable-length segment, incl. translating from scratch
                    Tp = round(rng.randint(0, max(0, g - a.stride)) / n * m)
                Tp = min(Tp, T)
                f.write(json.dumps({"src": "".join(u[:g]), "complete": g == n,
                                    "prefix": " ".join(w[:Tp]), "segment": " ".join(w[Tp:T])},
                                   ensure_ascii=False) + "\n")

    if a.kd:  # keep the existing held-out sets
        return
    # held-out newstest2018 sentences (disjoint from the pilot's 1000-sentence sample)
    val = pd.read_parquet(os.path.join(H1, "zh-en", "validation-00000-of-00001.parquet"))
    pilot = set(int(l) for l in open(os.path.join(H1, "newstest2018.zh-en.sample1000.idx")))
    rest = [i for i in range(len(val)) if i not in pilot
            and 10 <= len(units(val.translation[i]["zh"])) <= 120]
    rng.shuffle(rest)
    for name, idx in (("dev", rest[:200]), ("test", rest[200:700])):
        with open(os.path.join(a.outdir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for i in sorted(idx):
                t = val.translation[i]
                f.write(json.dumps({"id": int(i), "zh": t["zh"].strip(), "en": t["en"].strip()},
                                   ensure_ascii=False) + "\n")
    print(f"train pairs {len(pairs)}, held-out dev 200 / test 500")


if __name__ == "__main__":
    main()
