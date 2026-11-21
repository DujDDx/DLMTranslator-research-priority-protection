#!/bin/bash
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
R="--reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.5"
run() { CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev.jsonl --encdec ../models/$1 --k 4 $2 --out ../stream/dev200_$3.jsonl > ../logs/encdec_$3.log 2>&1; }
run nllb-200-distilled-600M "" nllb_k4_none
run nllb-200-distilled-600M "$R" nllb_k4_dream_edit3_th0.5
# opus-mt: wait for download, convert to safetensors
until grep -q "opus-mt-zh-en downloaded" ../logs/dl_encdec.log; do sleep 30; done
M=/mnt/hdd2/workspace/translate/models/opus-mt-zh-en
if [ ! -f $M/model.safetensors ]; then (cd $M && $PY - <<'PYEOF'
import torch
from safetensors.torch import save_file
sd = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
seen = set(); out = {}
for k, v in sd.items():
    p = v.data_ptr(); out[k] = v.clone().contiguous() if p in seen else v.contiguous(); seen.add(p)
save_file(out, "model.safetensors", metadata={"format": "pt"})
PYEOF
mv pytorch_model.bin pytorch_model.bin.orig); fi
run opus-mt-zh-en "" opus_k4_none
run opus-mt-zh-en "$R" opus_k4_dream_edit3_th0.5
$PY stream_metrics.py ../stream/dev200_v4kd_k4_none.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.5.jsonl ../stream/dev200_nllb_*.jsonl ../stream/dev200_opus_*.jsonl
echo ENCDEC_DONE
