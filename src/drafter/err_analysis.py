import json, sacrebleu, sys
from stream_metrics import sentence
def L(p): 
    R=[json.loads(l) for l in open(p)]; return {r["id"]:(sentence(r,4.0)["final"], r["en"], r["zh"]) for r in R}
for d in ["v4kd","opus","nllb"]:
    on=L(f"../stream/dev200_{d}_k4_none.jsonl"); off=L(f"../stream/dev200_{d}_k1000_none.jsonl")
    ids=sorted(on); hyp=[on[i][0] for i in ids]; ref=[on[i][1] for i in ids]; offh=[off[i][0] for i in ids]
    b=sacrebleu.corpus_bleu(hyp,[ref]); bo=sacrebleu.corpus_bleu(offh,[ref])
    lr=sum(len(h.split()) for h in hyp)/sum(len(r.split()) for r in ref)
    lro=sum(len(h.split()) for h in offh)/sum(len(r.split()) for r in ref)
    short=sum(len(h.split())<0.7*len(o.split()) for h,o in zip(hyp,offh))/len(ids)
    longer=sum(len(h.split())>1.3*len(o.split()) for h,o in zip(hyp,offh))/len(ids)
    agree=sacrebleu.corpus_bleu(hyp,[offh]).score
    chrf=sacrebleu.corpus_chrf(hyp,[ref]).score
    print(f"{d:5} BLEU stream {b.score:5.2f} (prec {'/'.join(f'{p:.0f}' for p in b.precisions)} BP {b.bp:.2f}) | offline {bo.score:5.2f} | len ratio {lr:.2f} (off {lro:.2f}) | <0.7x offline len {short:.0%} >1.3x {longer:.0%} | BLEU(stream vs own offline) {agree:.1f} | chrF {chrf:.1f}")
