"""MetricX-24 hybrid (reference-based; lower = better, 0..25) of final outputs of stream.py logs.
Writes <log>.metricx.json {system, ids, seg}.  Model/tokenizer from hf-mirror (google/metricx-24-hybrid-large-v2p6,
google/mt5-xl tokenizer); scoring head re-implemented from github google-research/metricx (metricx24/models.py: logit of <extra_id_10>, clipped 0..25).
  CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python metricx_score.py ../stream/test500_*.jsonl"""
import json, os, sys
import torch, transformers
from stream_metrics import sentence

M = "/mnt/hdd5/workspace/translate/models/"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = transformers.AutoTokenizer.from_pretrained(M + "mt5-xl-fast")
model = transformers.MT5ForConditionalGeneration.from_pretrained(M + "metricx24-large", torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
BS = int(os.environ.get("MX_BS", "16"))
for p in sys.argv[1:]:
    out = p[:-6] + ".metricx.json"
    if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(p):
        print(f"{os.path.basename(p):60s} MetricX {json.load(open(out))['system']:.3f} (cached)"); continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    txt = ["source: " + r["zh"] + " candidate: " + sentence(r, 4.0)["final"] + " reference: " + r["en"] for r in recs]
    enc = [tok(t, max_length=1536, truncation=True)["input_ids"][:-1] for t in txt]  # drop EOS as in predict.py
    order = sorted(range(len(enc)), key=lambda i: len(enc[i])); seg = [0.0] * len(enc)
    with torch.no_grad():
        for b in range(0, len(order), BS):
            idx = order[b:b + BS]; L = max(len(enc[i]) for i in idx)
            ids = torch.tensor([enc[i] + [tok.pad_token_id] * (L - len(enc[i])) for i in idx], device=dev)
            am = (torch.arange(L, device=dev)[None] < torch.tensor([len(enc[i]) for i in idx], device=dev)[:, None]).long()
            z = torch.zeros(len(idx), 1, dtype=torch.long, device=dev)  # one dummy decoder step, as in metricx24/models.py
            pr = model(input_ids=ids, attention_mask=am, decoder_input_ids=z).logits[:, 0, 250089].float().clamp(0, 25).tolist()
            for i, v in zip(idx, pr):
                seg[i] = v
    sysv = sum(seg) / len(seg)
    json.dump({"system": sysv, "ids": [r["id"] for r in recs], "seg": seg}, open(out, "w"))
    print(f"{os.path.basename(p):60s} MetricX {sysv:.3f}", flush=True)
