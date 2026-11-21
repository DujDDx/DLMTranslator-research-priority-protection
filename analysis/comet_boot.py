import json, random, sys
def load(p):
    j = json.load(open(p)); return dict(zip(j["ids"], j["seg"]))
b = load(sys.argv[1])
for p in sys.argv[2:]:
    s = load(p); ids = sorted(set(b) & set(s)); d = [s[i] - b[i] for i in ids]; n = len(d)
    random.seed(0); bs = sorted(sum(random.choice(d) for _ in range(n)) / n for _ in range(2000))
    m = sum(d) / n; pv = sum(x <= 0 for x in bs) / 2000 if m > 0 else sum(x >= 0 for x in bs) / 2000
    print(f"COMET {p.split('/')[-1]:60s} n {n} d {m:+.4f} CI [{bs[50]:+.4f},{bs[1949]:+.4f}] p {pv:.3f}")
