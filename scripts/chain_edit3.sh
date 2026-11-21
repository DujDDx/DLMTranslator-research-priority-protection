#!/bin/bash
# epoch 2 continuation (new data order, lr 5e-5) + e2e on dev200 for edit2 vs edit3
cd /mnt/hdd2/workspace/translate/reviser
PY=../.venv/bin/python
N=dream_edit3
mkdir -p /mnt/hdd5/workspace/translate/ckpt/$N; ln -sfn /mnt/hdd5/workspace/translate/ckpt/$N ../ckpt/$N
[ -f ../ckpt/$N/final/head.pt ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py train --data data/clean_more --out ../ckpt/$N --lr 5e-5 --init ../ckpt/dream_edit2/final --seed 1
cd ../drafter
A="--test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4"
[ -s ../stream/dev200_v4kd_k4_none.jsonl ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --reviser none --out ../stream/dev200_v4kd_k4_none.jsonl > /dev/null 2>&1
for M in dream_edit3 dream_edit2; do for TH in 0.5 0.4 0.6; do
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py $A --reviser dreamedit --reviser-ckpt ../ckpt/$M/final --th $TH --out ../stream/dev200_v4kd_k4_${M}_th$TH.jsonl > /dev/null 2>&1
done; done
$PY stream_metrics.py ../stream/dev200_v4kd_k4_*.jsonl
echo EDIT3_DONE
