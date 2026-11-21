#!/bin/bash
# budget part 3: Dream-7B reviser at k=2,6 with 1.5B drafter (needs GPU0+2); waits for Fast-dLLM e2 branch (PID 4108113) to finish
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1

cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
for K in 2 6; do
  [ -s ../stream/dev200_v4kd_k${K}_dream3_th0.4.jsonl ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4 --out ../stream/dev200_v4kd_k${K}_dream3_th0.4.jsonl > ../logs/b3_k$K.log 2>&1
done
$PY stream_metrics.py ../stream/dev200_v4kd_k?_none.jsonl ../stream/dev200_v4kd_k[26]_dream3_th0.4.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.4.jsonl
echo BUDGET3_DONE
