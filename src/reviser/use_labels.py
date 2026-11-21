#!/usr/bin/env python3
"""Turn annotate.py chunk outputs into reviser data with clean targets.

target := clean_target; type := "fix" if the annotator changed the draft else "keep".
The old re-translation target is kept as `retrans_target` for reference.

  python use_labels.py --labels ../labels/wmt18_all_8b --out data/clean_wmt18
"""
import argparse
import glob
import json
import os
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-keep-ratio", type=float, default=0,
                    help="train only: cap keep samples at this multiple of fix samples (0 = no cap)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split_dir in sorted(glob.glob(os.path.join(a.labels, "*"))):
        split = os.path.basename(split_dir)
        rows = []
        for p in sorted(glob.glob(os.path.join(split_dir, "chunk*.jsonl"))):
            for l in open(p, encoding="utf-8"):
                x = json.loads(l)
                if not x["clean_target"]:
                    continue
                rows.append({**x, "retrans_target": x["target"], "target": x["clean_target"],
                             "orig_type": x["type"], "type": "fix" if x["changed"] else "keep"})
        if split == "train" and a.max_keep_ratio:
            fix = [r for r in rows if r["type"] == "fix"]
            keep = [r for r in rows if r["type"] == "keep"][: int(a.max_keep_ratio * len(fix))]
            rows = fix + keep
        with open(os.path.join(a.out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows), dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()
