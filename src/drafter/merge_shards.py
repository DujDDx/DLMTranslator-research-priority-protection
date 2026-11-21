"""merge_shards.py OUT PART1 [PART2 ...]: union by id (first wins), sorted by id, written to OUT"""
import json, sys
recs = {}
for p in sys.argv[2:]:
    try:
        for l in open(p, encoding="utf-8"):
            x = json.loads(l); recs.setdefault(x["id"], l if l.endswith("\n") else l + "\n")
    except FileNotFoundError:
        pass
with open(sys.argv[1] + ".tmp", "w", encoding="utf-8") as f:
    f.writelines(recs[k] for k in sorted(recs))
import os; os.replace(sys.argv[1] + ".tmp", sys.argv[1]); print(sys.argv[1], len(recs))
