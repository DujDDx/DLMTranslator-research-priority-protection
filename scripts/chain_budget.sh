#!/bin/bash
# budget study, part 1 (fits next to the running GPU0 job): 0.5B wait-k drafter + drafter-only k sweep on dev200
cd /mnt/hdd2/workspace/translate
export HF_ENDPOINT=https://hf-mirror.com
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
[ -f ckpt/drafter05_lora_v4kd/adapter/adapter_config.json ] || CUDA_VISIBLE_DEVICES=0 $PY drafter/train_drafter.py --data drafter/data/train_kd.jsonl \
   --model /mnt/hdd2/workspace/translate/models/Qwen2.5-0.5B-Instruct --out ckpt/drafter05_lora_v4kd --style chat > logs/train_drafter05_v4kd.log 2>&1
cd drafter
for K in 2 6 8; do
  CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k $K --out ../stream/dev200_v4kd_k${K}_none.jsonl > /dev/null 2>&1
done
for K in 2 4 6 8; do
  CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl --base /mnt/hdd2/workspace/translate/models/Qwen2.5-0.5B-Instruct --adapter ../ckpt/drafter05_lora_v4kd/adapter --k $K --out ../stream/dev200_d05_k${K}_none.jsonl > /dev/null 2>&1
done
$PY stream_metrics.py ../stream/dev200_v4kd_k?_none.jsonl ../stream/dev200_d05_k?_none.jsonl ../stream/dev200_opus_k4_none.jsonl
echo BUDGET1_DONE
