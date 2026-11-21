#!/bin/bash
# zero-shot pretrained DLM revisers: offline test windows + e2e k=4 dev100 (GPUs: drafter GPU0, DLM GPU1+2)
cd /mnt/hdd2/workspace/translate/reviser
export HF_ENDPOINT=https://hf-mirror.com
PY=../.venv/bin/python
for spec in "dream Dream-v0-Instruct-7B" "llada LLaDA-8B-Instruct"; do
  set -- $spec; kind=$1; m=$2
  until grep -q "$m downloaded" ../logs/dl_dlm.log; do sleep 60; done
  echo "== $kind offline smoke"
  CUDA_VISIBLE_DEVICES=1,2 $PY dlm_zeroshot.py --kind $kind --model ../models/$m --inp data/clean_wmt18/test.jsonl \
     --out ../preds/${kind}_zs.S16.test.jsonl --steps 16 || { echo "$kind FAILED"; continue; }
  $PY evaluate.py ../preds/${kind}_zs.S16.test.jsonl
  echo "== $kind e2e"
  (cd ../drafter && CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev100.jsonl \
     --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser dlm --dlm-kind $kind \
     --reviser-ckpt ../models/$m --dlm-steps 16 --out ../stream/dev100_v4kd_k4_${kind}zs.jsonl)
done
cd ../drafter; $PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_diffA17.jsonl \
  ../stream/dev100_v4kd_k4_llm8b.jsonl ../stream/dev100_v4kd_k4_dreamzs.jsonl ../stream/dev100_v4kd_k4_lladazs.jsonl ../stream/dev100_v4kd_k8_none.jsonl
echo DLMZS_DONE
