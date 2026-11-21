"""Group streaming results by drafter architecture (decoder-only vs encoder-decoder).
usage: summarize_arch.py SPLIT(dev200|test500) > table.md"""
import sys, glob, json, re, os, sacrebleu
from stream_metrics import sentence
split = sys.argv[1]
DRAFTER = {"nllbwk": ("encoder-decoder", "NLLB-600M wait-k FT"), "opuswk": ("encoder-decoder", "opus-mt wait-k FT"), "v4kd": ("decoder-only", "Qwen2.5-1.5B wait-k LoRA"), "d05": ("decoder-only", "Qwen2.5-0.5B wait-k LoRA"),
           "opus": ("encoder-decoder", "opus-mt-zh-en (77M)"), "nllb": ("encoder-decoder", "NLLB-600M")}
REV = [("dream3_th0.4", "Dream-7B edit3 th0.4"), ("dream_edit3_th0.4", "Dream-7B edit3 th0.4"), ("dream_edit3_th0.5", "Dream-7B edit3 th0.5"),
       ("sdar4_th0.4", "SDAR-4B th0.4"), ("edit_sdar4_th0.4", "SDAR-4B th0.4"),
       ("fdl_th0.4", "Fast-dLLM-1.5B th0.4"), ("edit_fastdllm_th0.4", "Fast-dLLM-1.5B th0.4"), ("fdl", "Fast-dLLM-1.5B th0.4"), ("none", "none")]
rows = {}
for p in sorted(glob.glob(f"../stream/{split}_*_k*_*.jsonl")):
    m = re.match(rf"{split}_(\w+?)_k(\d+)_(.+)\.jsonl$", os.path.basename(p))
    if not m or m.group(1) not in DRAFTER: continue
    rv = dict(REV).get(m.group(3))
    if rv is None: continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    if len(recs) < {"dev200": 200, "test500": 500}[split]: continue  # still running
    ss = [sentence(r, 4.0) for r in recs]
    bleu = sacrebleu.corpus_bleu([s["final"] for s in ss], [[r["en"] for r in recs]]).score
    mt = json.load(open(p[:-6] + ".metrics.json")) if os.path.exists(p[:-6] + ".metrics.json") else None
    key = (DRAFTER[m.group(1)][0], DRAFTER[m.group(1)][1], rv, int(m.group(2)))
    rows[key] = (bleu, mt)
for arch in ("decoder-only", "encoder-decoder"):
    print(f"\n### {split}: {arch} drafters\n\n| drafter | reviser | k | BLEU | NE | CA-RAL(s) | drafter ms/step | reviser ms/step |\n|---|---|---|---|---|---|---|---|")
    for (a, d, rv, k), (b, mt) in sorted(rows.items(), key=lambda x: (x[0][1], x[0][2] != "none", x[0][2], x[0][3])):
        if a != arch: continue
        g = lambda *ks: next((f"{mt[k_]:.3g}" for k_ in ks if mt and k_ in mt), "—")
        print(f"| {d} | {rv} | {k} | {b:.2f} | {g('NE')} | {g('CA_RAL')} | {g('dr_ms_step')} | {g('rv_ms_step')} |")
