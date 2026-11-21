#!/usr/bin/env python3
"""Build reviser samples (draft window -> target window) from re-translation logs.

Input: JSONL from `h1/h1_locality.py generate` (one row per sentence/step).
For each consecutive pair of steps (prev display P, new re-translation C):

  committed = P[:len(P)-W]          (must be unchanged in C)
  draft     = P[len(P)-W:]          (window the reviser may edit)
  target    = C[len(committed):j_end]  where j_end is the position in C that
              corresponds to the end of P (content after it is new appended
              material that the *drafter*, not the reviser, should produce)

Sample types:
  keep       P is a prefix of C (no revision needed)          target == draft
  revise     revision that moves toward the final translation target == C window
  keep_hard  C erased tokens that the final translation keeps target == draft
             (the re-translation flickered; a good reviser should not follow)
Neutral revisions (both P and C disagree with the final) are dropped.

Units are whitespace words of the raw hypotheses; trailing sentence punctuation
is stripped on non-final steps (offline models close every prefix with '.').
"""
import argparse
import difflib
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "h1"))
from h1_locality import looks_like_refusal  # noqa: E402

END_PUNCT = ".!?。！？…"


def words(hyp, final):
    w = hyp.split()
    if not final and w:
        last = w[-1].rstrip(END_PUNCT)
        w = w[:-1] + ([last] if last else [])
    return w


def lcp(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def end_in_cur(P, C):
    """Index in C corresponding to the end of P."""
    j_end = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=P, b=C, autojunk=False).get_opcodes():
        if i1 >= len(P):          # pure append after P
            break
        if tag == "replace" and i2 == len(P) and (j2 - j1) > (i2 - i1):
            j_end = j1 + (i2 - i1)  # tail replace: extra tokens count as append
        else:
            j_end = j2
    return j_end


def split_of(key, test_frac, dev_frac):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10000 / 10000
    return "test" if h < test_frac else "dev" if h < test_frac + dev_frac else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--window", type=int, default=24, help="draft window in words")
    ap.add_argument("--max-growth", type=int, default=8,
                    help="drop samples whose target is longer than draft by more")
    ap.add_argument("--keep-ratio", type=float, default=1.0,
                    help="keep samples per revise sample in train (subsampled)")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-neutral", action="store_true",
                    help="keep neutral revisions too (for re-labelling with an LLM annotator)")
    a = ap.parse_args()

    groups = defaultdict(list)
    for path in a.inp:
        tag = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                groups[f"{tag}:{r['id']}"].append(r)

    out = defaultdict(list)
    stats = Counter()
    for key, rs in groups.items():
        rs.sort(key=lambda r: r["step"])
        rs = [r for r in rs[:-1] if not looks_like_refusal(r["hyp"], r["src_prefix"])] + rs[-1:]
        if len(rs) < 2:
            continue
        seqs = [words(r["hyp"], i == len(rs) - 1) for i, r in enumerate(rs)]
        final = seqs[-1]
        split = split_of(key, a.test_frac, a.dev_frac)
        for s in range(1, len(rs)):
            P, C = seqs[s - 1], seqs[s]
            if not P:
                continue
            stats["transitions"] += 1
            L = lcp(P, C)
            ws = max(0, len(P) - a.window)
            committed, draft = P[:ws], P[ws:]
            if len(P) - L > len(draft):
                stats["skip_outside_window"] += 1
                continue
            if L == len(P):
                typ, target = "keep", draft
            else:
                lf_p, lf_c = lcp(P, final), lcp(C, final)
                if lf_c > L and lf_p <= L:
                    typ = "revise"
                    target = C[ws:end_in_cur(P, C)]
                elif lf_p > L:
                    typ, target = "keep_hard", draft
                elif a.include_neutral:
                    typ = "neutral"
                    target = C[ws:end_in_cur(P, C)]
                else:
                    stats["skip_neutral"] += 1
                    continue
            if len(target) - len(draft) > a.max_growth or not target:
                stats["skip_growth"] += 1
                continue
            stats[f"{split}_{typ}"] += 1
            out[split].append({
                "key": key, "step": rs[s]["step"], "type": typ,
                "src_prefix": rs[s]["src_prefix"],
                "src_frac": round(rs[s]["src_units"] / rs[s]["src_total"], 3),
                "committed": " ".join(committed), "draft": " ".join(draft),
                "target": " ".join(target),
            })

    rng = random.Random(a.seed)
    tr = out["train"]
    rev = [x for x in tr if x["type"] != "keep"]
    keep = [x for x in tr if x["type"] == "keep"]
    n_keep = min(len(keep), int(a.keep_ratio * len(rev)))
    out["train"] = rev + rng.sample(keep, n_keep)
    rng.shuffle(out["train"])
    stats["train_keep_after_subsample"] = n_keep

    os.makedirs(a.outdir, exist_ok=True)
    for split, xs in out.items():
        with open(os.path.join(a.outdir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for x in xs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(a.outdir, "stats.json"), "w") as f:
        json.dump(dict(stats), f, indent=2)
    for k, v in sorted(stats.items()):
        print(f"{k:>28}: {v}")


if __name__ == "__main__":
    main()
