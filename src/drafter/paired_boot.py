"""paired bootstrap BLEU: paired_boot.py BASE.jsonl SYS1.jsonl [SYS2 ...]"""
import sys, json, random, sacrebleu
from stream_metrics import sentence
def load(p):
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    return {r["id"]: (sentence(r, 4.0)["final"], r["en"]) for r in recs}
base = load(sys.argv[1]); random.seed(0)
for p in sys.argv[2:]:
    sysd = load(p); ids = sorted(set(base) & set(sysd)); refs = [base[i][1] for i in ids]
    b = [base[i][0] for i in ids]; s = [sysd[i][0] for i in ids]
    bl = lambda h, ix: sacrebleu.corpus_bleu([h[j] for j in ix], [[refs[j] for j in ix]]).score
    full = range(len(ids)); d0 = bl(s, full) - bl(b, full); ds = []
    for _ in range(1000):
        ix = [random.randrange(len(ids)) for _ in ids]; ds.append(bl(s, ix) - bl(b, ix))
    ds.sort(); pv = sum(d <= 0 for d in ds) / 1000 if d0 > 0 else sum(d >= 0 for d in ds) / 1000
    print(f"{p.split('/')[-1]:<40} n {len(ids)} dBLEU {d0:+.2f} CI [{ds[25]:+.2f},{ds[974]:+.2f}] p {pv:.3f}")
