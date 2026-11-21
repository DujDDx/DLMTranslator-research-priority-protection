import json, sys, torch, math
sys.path.insert(0, '/mnt/hdd2/workspace/translate/reviser')
import dream_edit as de
from evaluate import ed
ck = sys.argv[1]
rows = [json.loads(l) for l in open('data/clean_more/dev.jsonl')]
r = de.DreamEditReviser(ck, skip0=False)
tp = fp = fn = 0; d0 = d1 = 0; ex = 0; nfill = 0
for x in rows:
    d, t = x['draft'].split(), x['clean_target'].split()
    if not d: continue
    dd, W, p, wp = r.detect(x)
    ch, ia, ib, spans, ins = de.word_edits(d, t)
    pred = (wp[:, 0] >= 0.5).int().tolist()
    for a, b in zip(pred, ch):
        tp += a and b; fp += a and not b; fn += b and not a
    if not spans and not ins: continue
    cv = de.build_canvas(r.tok, W, [(i, j, None) for i, j, _ in spans], {k: None for k in ins}, r.G, r.I)
    canvas, slots = cv
    P = len(p)
    seq = torch.tensor([p + canvas], device=r.dev)
    todo = set(P + q for sp, _ in slots for q in sp)
    per = max(1, math.ceil(len(todo) / r.S))
    with torch.no_grad():
        while todo:
            h = r.em.hidden(seq, "full", None)[0]
            idx = sorted(todo)
            lg = r.em.core.lm_head(h[[q - 1 for q in idx]]).float()
            conf, pr = lg.softmax(-1).max(-1)
            for o in conf.argsort(descending=True)[:per].tolist():
                seq[0, idx[o]] = pr[o]; todo.discard(idx[o])
    out = " ".join(r.tok.decode([i for i in seq[0, P:].tolist() if i not in (de.NULL, de.MASK)], skip_special_tokens=True).split())
    d0 += ed(x['draft'], x['clean_target']); d1 += ed(out, x['clean_target']); ex += out == " ".join(t); nfill += 1
    if nfill <= 8: print('D', x['draft'], '\nT', x['clean_target'], '\nO', out, '\n')
print(f"detect@0.5 change-word P {tp/max(1,tp+fp):.3f} R {tp/max(1,tp+fn):.3f}")
print(f"oracle-position infill: n {nfill} EM {ex/nfill:.3f} residual {d1/d0:.3f}")
