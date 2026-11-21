#!/bin/bash
# (a) GPU1,2: train SDAR-4B edit reviser ; (b) GPU0: Fast-dLLM reviser with more infill steps (S=1,4)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/reviser
PY=../.venv/bin/python
mkdir -p /mnt/hdd5/workspace/translate/ckpt/edit_sdar4; ln -sfn /mnt/hdd5/workspace/translate/ckpt/edit_sdar4 ../ckpt/edit_sdar4
( [ -f ../ckpt/edit_sdar4/final/head.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=1,2 $PY dream_edit.py train --data data/clean_more --out ../ckpt/edit_sdar4 --lr 2e-4 > ../logs/train_edit_sdar4.log 2>&1
  DLM=sdar4 CUDA_VISIBLE_DEVICES=1,2 $PY diag_edit.py ../ckpt/edit_sdar4/final 2>&1 | grep -E "^detect|^oracle" > ../logs/ev_sdar4.txt
  cd ../drafter; for TH in 0.4 0.5; do DLM=sdar4 CUDA_VISIBLE_DEVICES=1,2 $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_sdar4/final --th $TH --out ../stream/dev200_v4kd_k4_edit_sdar4_th$TH.jsonl > ../logs/e2e_sdar4_th$TH.log 2>&1; done ) &
( cd ../drafter; for S in 1 4; do DLM=fastdllm CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4 --rev-S $S --out ../stream/dev200_v4kd_k4_fdl_S$S.jsonl > ../logs/e2e_fdl_S$S.log 2>&1; done ) &
wait
cd ../drafter; cat ../logs/ev_sdar4.txt
$PY stream_metrics.py ../stream/dev200_v4kd_k4_edit_fastdllm_th0.4.jsonl ../stream/dev200_v4kd_k4_fdl_S?.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.[45].jsonl ../stream/dev200_v4kd_k4_edit_sdar4_th0.[45].jsonl
echo R4_DONE
