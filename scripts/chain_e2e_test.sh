#!/bin/bash
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/test.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4"
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --reviser none --out ../stream/test500_v4kd_k4_none.jsonl > /dev/null 2>&1
for TH in 0.5 0.6 0.4; do
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit2/final --th $TH --out ../stream/test500_v4kd_k4_dream_edit2_th$TH.jsonl > /dev/null 2>&1
$PY stream_metrics.py ../stream/test500_v4kd_k4_*.jsonl
done
echo E2ETEST_DONE
