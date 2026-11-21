#!/bin/bash
# budget part 2 (GPU2 only, 16GB): Fast-dLLM e1 reviser on weaker/faster drafter settings
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
R="--reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4"
export DLM=fastdllm CUDA_VISIBLE_DEVICES=2
for K in 2 4; do
  [ -s ../stream/dev200_d05_k${K}_fdl.jsonl ] || $PY stream.py --test data/dev.jsonl --base /mnt/hdd2/workspace/translate/models/Qwen2.5-0.5B-Instruct --adapter ../ckpt/drafter05_lora_v4kd/adapter --k $K $R --out ../stream/dev200_d05_k${K}_fdl.jsonl > ../logs/b2_d05_k$K.log 2>&1
done
for K in 2; do
  [ -s ../stream/dev200_v4kd_k${K}_fdl.jsonl ] || $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k $K $R --out ../stream/dev200_v4kd_k${K}_fdl.jsonl > ../logs/b2_v4kd_k$K.log 2>&1
done
$PY stream_metrics.py ../stream/dev200_*_k?_none.jsonl ../stream/dev200_*_k?_fdl.jsonl ../stream/dev200_v4kd_k4_edit_fastdllm_th0.4.jsonl
echo BUDGET2_DONE
