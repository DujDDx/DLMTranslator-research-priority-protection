import json, sys, re
sys.path.insert(0, ".")
from stream_metrics import sentence, key
def art(s):
    w = s.split(); k = [key(x) for x in w]
    rep = any(k[i] == k[i+1] and k[i].isalpha() for i in range(len(k)-1))
    frag = bool(re.search(r"(\w{3,})\1", s)) or bool(re.search(r"[,.]{2,}|,\s*,|\b(of|the|a|with|and|to|in)\s+\1\b", s))
    cjk = bool(re.search(r"[一-鿿]", s))
    return rep, frag, cjk
for p in sys.argv[1:]:
    R = [json.loads(l) for l in open(p)]; n = len(R); c = [0, 0, 0]; anyc = 0
    for r in R:
        a = art(sentence(r, 4.0)["final"]); c = [x + y for x, y in zip(c, a)]; anyc += any(a)
    print(f"{p.split('/')[-1]:55s} rep {c[0]/n:.3f} frag {c[1]/n:.3f} cjk {c[2]/n:.3f} any {anyc/n:.3f}")
