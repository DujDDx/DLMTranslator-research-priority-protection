#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/test.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter"
for K in 4 2 6; do O=v4kd_k${K}_dream3_th0.4; [ -s ../stream/test500_$O.jsonl ] || CUDA_VISIBLE_DEVICES=1,2 $PY stream.py $A --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4 --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; done
echo FINAL1B_DONE
