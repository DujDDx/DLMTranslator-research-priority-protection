import json, sys, statistics as st
sys.path.insert(0, ".")
from stream_metrics import sentence, key
S="../stream/"
def comet(split, n):
    j=json.load(open(f"{S}{split}_{n}.comet.json")); return dict(zip(j["ids"], j["seg"]))
def logs(split, n):
    return {r["id"]: r for r in map(json.loads, open(f"{S}{split}_{n}.jsonl"))}
OURS="nllbwk_k4_v2sdar4_Afixw_th0.7_fr"; BASE="nllboff_ssbd_m8"
rows=[]
for split in ["test500","x1k"]:
    co, cb = comet(split, OURS), comet(split, BASE); lo, lb = logs(split, OURS), logs(split, BASE)
    cd = comet(split,"nllbwk_k4_none") if split=="test500" else {}
    for i in co:
        fo = sentence(lo[i],4.0)["final"].split(); fb = sentence(lb[i],4.0)["final"].split()
        a=[key(w) for w in fo]; b=[key(w) for w in fb]; m=0
        while m<min(len(a),len(b)) and a[m]==b[m]: m+=1
        steps=lo[i]["steps"]
        rows.append(dict(split=split,id=i,d=co[i]-cb[i],co=co[i],cb=cb[i],cd=cd.get(i),lo=len(fo),lb=len(fb),
            div=m, same=a==b, nzh=len(lo[i]["zh"]), nrev=sum(s["revised"] for s in steps),
            frrev=steps[-1]["revised"] and steps[-1]["n_new"]==0,
            commit_div = m < len(fo)-24))
n=len(rows); print("n",n, "mean d %.4f"%st.mean(r["d"] for r in rows))
print("identical to offline: %.1f%%"%(100*sum(r["same"] for r in rows)/n))
for lab,f in [("worse<-0.05",lambda r:r["d"]<-0.05),("better>0.05",lambda r:r["d"]>0.05),("|d|<=0.05",lambda r:abs(r["d"])<=0.05)]:
    R=[r for r in rows if f(r)]; 
    print(f"{lab:12s} {len(R):4d} ({100*len(R)/n:.1f}%) sum d {sum(r['d'] for r in R):+.2f} len ratio {st.mean(r['lo']/max(1,r['lb']) for r in R):.3f} "
          f"long(>24w) {st.mean(r['lo']>24 for r in R):.2f} div-in-commit {st.mean(r['commit_div'] for r in R):.2f} zh {st.mean(r['nzh'] for r in R):.0f}")
# by length bucket
print("\nby zh length")
for lo_,hi in [(0,30),(30,50),(50,70),(70,100),(100,999)]:
    R=[r for r in rows if lo_<=r["nzh"]<hi]
    if R: print(f"{lo_:3d}-{hi:3d} n {len(R):4d} d {st.mean(r['d'] for r in R):+.4f} ours {st.mean(r['co'] for r in R):.4f} ssbd {st.mean(r['cb'] for r in R):.4f} lenratio {sum(r['lo'] for r in R)/sum(r['lb'] for r in R):.3f}")
# omission / addition
W=[r for r in rows if r["d"]<-0.05]
print("\nworse: shorter<0.85x %.2f longer>1.15x %.2f"%(st.mean(r['lo']<0.85*r['lb'] for r in W), st.mean(r['lo']>1.15*r['lb'] for r in W)))
T=[r for r in rows if r["cd"] is not None]
print("\ntest500 drafter-only k4 comet %.4f ours %.4f ssbd %.4f"%(st.mean(r['cd'] for r in T),st.mean(r['co'] for r in T),st.mean(r['cb'] for r in T)))
bad=[r for r in T if r["d"]<-0.05]
print("worse sents: drafter also bad (cd<cb-0.05) %.2f ; reviser made worse than drafter (co<cd-0.03) %.2f"%(
  st.mean(r['cd']<r['cb']-0.05 for r in bad), st.mean(r['co']<r['cd']-0.03 for r in bad)))
json.dump(rows,open("../analysis/fail1_rows.json","w"))
