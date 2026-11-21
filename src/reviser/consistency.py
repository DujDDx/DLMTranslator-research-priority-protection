#!/usr/bin/env python3
"""Label consistency between annotator runs on the same windows.
usage: consistency.py ref.jsonl other1.jsonl [other2.jsonl ...]"""
import json, sys, re
def norm(s): return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())
def load(p): return {x["key"] + "|" + x["draft"] + "|" + x["src_prefix"]: x for x in map(json.loads, open(p))}
def stats(A, B, f):
    ks = [k for k in A if k in B]
    ca = [f(A[k]["clean_target"]) != f(A[k]["draft"]) for k in ks]
    cb = [f(B[k]["clean_target"]) != f(B[k]["draft"]) for k in ks]
    n = len(ks); po = sum(a == b for a, b in zip(ca, cb)) / n
    pa, pb = sum(ca) / n, sum(cb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1
    both = [k for k, a, b in zip(ks, ca, cb) if a and b]
    same = sum(f(A[k]["clean_target"]) == f(B[k]["clean_target"]) for k in both)
    anych = sum(a or b for a, b in zip(ca, cb))
    return n, pa, pb, kappa, len(both), same, anych
ref = load(sys.argv[1])
for p in sys.argv[2:]:
    o = load(p)
    for name, f in [("raw", lambda s: " ".join(s.split())), ("norm", norm)]:
        n, pa, pb, k, nb, same, anych = stats(ref, o, f)
        print(f"{p.split('/')[-2]:22s} {name:4s} n={n} chg_ref={pa:.3f} chg_other={pb:.3f} kappa={k:.3f} "
              f"both_changed={nb} same_target={same} ({same/max(nb,1):.2f}) | identical-edit/any-edit={same}/{anych} ({same/max(anych,1):.2f})")
