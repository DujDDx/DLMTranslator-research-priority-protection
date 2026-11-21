#!/bin/bash
# test500 budget grid with 1.5B drafter. GPU0: drafter-only k sweep + small revisers ; GPU1,2: Dream-7B (edit3)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/test.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter"
run() { G=$1; D=$2; O=$3; shift 3; [ -s ../stream/test500_$O.jsonl ] || DLM=$D CUDA_VISIBLE_DEVICES=$G $PY stream.py $A "$@" --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; }
( for K in 2 6 8; do run 0 dream v4kd_k${K}_none --k $K; done
  run 0 fastdllm v4kd_k4_fdl_th0.4 --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4
  run 0 sdar4 v4kd_k4_sdar4_th0.4 --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_sdar4/final --th 0.4
  run 0 fastdllm v4kd_k2_fdl_th0.4 --k 2 --reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4 ) &
( for K in 4 2 6; do run 1,2 dream v4kd_k${K}_dream3_th0.4 --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4; done ) &
wait
$PY stream_metrics.py ../stream/test500_v4kd_k?_none.jsonl ../stream/test500_v4kd_k?_*th0.4.jsonl
echo FINAL1_DONE
