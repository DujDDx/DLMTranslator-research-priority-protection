#!/usr/bin/env python3
"""Score reviser predictions.

Input JSONL rows must have: type, draft, target, pred; optional: nfe (number of
forward passes) and sec (wall time for this sample).

Metrics (word level, whitespace tokens):
  revise     EM (pred == target) and error reduction
             ER = 1 - sum ed(pred, target) / sum ed(draft, target)
  keep*      unchanged rate (pred == draft) and words changed per sample
  all        residual edit ratio sum ed(pred,target) / sum ed(draft,target)
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict


def ed(a, b):
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def norm(t):
    t = t.lower().replace("’", "'").replace("canceled", "cancelled")
    return " ".join(re.findall(r"\w+(?:'\w+)?", t))


def normalize_rows(rows):
    return [{**r, "draft": norm(r["draft"]), "target": norm(r["target"]), "pred": norm(r["pred"])}
            for r in rows]


def score(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    res = {}
    for t, rs in by.items():
        d0 = sum(ed(r["draft"], r["target"]) for r in rs)
        d1 = sum(ed(r["pred"], r["target"]) for r in rs)
        m = {"n": len(rs),
             "EM": sum(r["pred"] == r["target"] for r in rs) / len(rs),
             "unchanged": sum(r["pred"] == r["draft"] for r in rs) / len(rs),
             "words_changed_per_sample": sum(ed(r["pred"], r["draft"]) for r in rs) / len(rs)}
        if d0:
            m["error_reduction"] = 1 - d1 / d0
        better = sum(ed(r["pred"], r["target"]) < ed(r["draft"], r["target"]) for r in rs)
        worse = sum(ed(r["pred"], r["target"]) > ed(r["draft"], r["target"]) for r in rs)
        m["improved"], m["worsened"] = better / len(rs), worse / len(rs)
        res[t] = m
    d0 = sum(ed(r["draft"], r["target"]) for r in rows)
    d1 = sum(ed(r["pred"], r["target"]) for r in rows)
    res["ALL"] = {"n": len(rows), "EM": sum(r["pred"] == r["target"] for r in rows) / len(rows),
                  "residual_edit_ratio": d1 / d0 if d0 else None}
    if rows and "nfe" in rows[0]:
        res["ALL"]["nfe_mean"] = st.mean(r["nfe"] for r in rows)
    if rows and "sec" in rows[0]:
        secs = sorted(r["sec"] for r in rows)
        res["ALL"]["ms_mean"] = 1000 * st.mean(secs)
        res["ALL"]["ms_p90"] = 1000 * secs[int(0.9 * len(secs)) - 1]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    a = ap.parse_args()
    for p in a.preds:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        out = {}
        for name, rr in (("raw", rows), ("norm", normalize_rows(rows))):
            res = out[name] = score(rr)
            print(f"\n== {p} [{name}]")
            for t in ["revise", "fix", "keep_hard", "keep", "ALL"]:
                if t in res:
                    print(f"{t:<10}" + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                for k, v in res[t].items()))
        with open(p.replace(".jsonl", ".scores.json"), "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
