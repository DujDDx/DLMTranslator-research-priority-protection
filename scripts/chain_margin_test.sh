#!/bin/bash
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/test.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit2/final"
for C in "0.5 0" "0.4 0"; do set -- $C
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --th $1 --margin $2 --out ../stream/test500_v4kd_k4_de2_th$1_m$2.jsonl > /dev/null 2>&1
done
$PY stream_metrics.py ../stream/test500_v4kd_k4_*.jsonl
echo MTEST_DONE
