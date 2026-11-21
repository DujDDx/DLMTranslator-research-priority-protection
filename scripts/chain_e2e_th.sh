#!/bin/bash
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
for TH in 0.5 0.4 0.3; do
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev100.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
  --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit2/final --th $TH --out ../stream/dev100_v4kd_k4_dream_edit2_th$TH.jsonl > /dev/null 2>&1
done
$PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_dream_edit2.jsonl ../stream/dev100_v4kd_k4_dream_edit2_th0.*.jsonl ../stream/dev100_v4kd_k4_llm8b.jsonl
echo E2ETH_DONE
