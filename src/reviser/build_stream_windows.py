#!/usr/bin/env python3
"""Reviser v2 samples from *our own drafter's* streaming logs (matched train/test distribution).

For each sentence log (stream.py output) pick up to --per steps (always incl. the final step with
prob --p-final) and emit annotate.py input:
  {key, step, src_prefix, src_frac, complete, committed, draft, k,
   age:   per draft word, #steps it has been displayed unchanged (prefix-stable since birth),
   stale: per draft word, #source chars that arrived after the word was written}
These two streaming features are inputs of the v2 evidence embedding (drafter rescoring probs are
computed at train/inference time by a teacher-forced drafter pass, see evidence.py).
  python build_stream_windows.py --inp 'data/nllbwk_raw/drafts.sh*.jsonl' --out data/nllbwk_raw/windows.jsonl
"""
import argparse, glob, json, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=24); ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--p-final", type=float, default=0.5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for p in sorted(glob.glob(a.inp)):
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                src = "".join(c for c in r["zh"] if not c.isspace())
                prev, birth, rows = [], [], []
                for si, s in enumerate(r["steps"]):
                    w = s["shown"].split()
                    lcp = 0
                    while lcp < min(len(w), len(prev)) and w[lcp] == prev[lcp]:
                        lcp += 1
                    birth = birth[:lcp] + [(si, s["g"])] * (len(w) - lcp)
                    prev = w
                    if w:
                        rows.append((si, s["g"], w, list(birth)))
                if not rows:
                    continue
                final, mid = rows[-1], rows[:-1]
                pick = []
                if rnd.random() < a.p_final or not mid:
                    pick.append(final)
                pick += rnd.sample(mid, min(len(mid), a.per - len(pick)))
                for si, g, w, b in pick:
                    ws = max(0, len(w) - a.W)
                    f.write(json.dumps({
                        "key": f"nw{r['id']}:k{r['k']}", "step": si, "k": r["k"],
                        "src_prefix": src[:g], "src_frac": round(g / len(src), 3), "complete": g >= len(src),
                        "committed": " ".join(w[:ws]), "draft": " ".join(w[ws:]),
                        "age": [si - bs for bs, _ in b[ws:]], "stale": [g - bg for _, bg in b[ws:]],
                        "ref": r["en"]}, ensure_ascii=False) + "\n")
                    n += 1
    print(n, "windows")


if __name__ == "__main__":
    main()
