#!/usr/bin/env python3
"""COMET-22 (Unbabel/wmt22-comet-da) of final outputs of stream.py logs; writes <log>.comet.json (system + segment scores).
  HF_ENDPOINT=https://hf-mirror.com ../.venv_comet/bin/python comet_score.py ../stream/test500_*.jsonl"""
import json, os, sys
from comet import download_model, load_from_checkpoint
from stream_metrics import sentence

model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
for p in sys.argv[1:]:
    out = p[:-6] + ".comet.json"
    if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(p):
        print(f"{os.path.basename(p):50s} COMET {json.load(open(out))['system']:.4f} (cached)"); continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    data = [{"src": r["zh"], "mt": sentence(r, 4.0)["final"], "ref": r["en"]} for r in recs]
    o = model.predict(data, batch_size=32, gpus=int(os.environ.get("COMET_GPUS", "1")), progress_bar=False)
    json.dump({"system": o.system_score, "ids": [r["id"] for r in recs], "seg": o.scores}, open(out, "w"))
    print(f"{os.path.basename(p):50s} COMET {o.system_score:.4f}", flush=True)
