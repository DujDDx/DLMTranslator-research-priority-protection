#!/bin/bash
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/dev100.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit2/final"
for TH in 0.4 0.3 0.5; do for M in 0 2 4; do
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --th $TH --margin $M --out ../stream/dev100_v4kd_k4_de2_th${TH}_m$M.jsonl > /dev/null 2>&1
done; done
$PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_dream_edit2_th0.[345].jsonl ../stream/dev100_v4kd_k4_de2_*.jsonl
echo MARGIN_DONE
