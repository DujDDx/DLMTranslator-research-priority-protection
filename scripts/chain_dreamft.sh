#!/bin/bash
# Dream-7B LoRA reviser: train on clean_more (GPU0-2), offline eval (mask S8 / draft K2), e2e k=4 dev100
cd /mnt/hdd2/workspace/translate/reviser
export HF_ENDPOINT=https://hf-mirror.com
PY=../.venv/bin/python
CK=$(readlink -f ../ckpt)/dream_lora
mkdir -p /mnt/hdd5/workspace/translate/ckpt/dream_lora; ln -sfn /mnt/hdd5/workspace/translate/ckpt/dream_lora ../ckpt/dream_lora
[ -d ../ckpt/dream_lora/final ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_ft.py train --data data/clean_more --out ../ckpt/dream_lora --save-every 1000
for cfg in "mask --steps 8" "draft --K 2 --tau 0.9"; do
  set -- $cfg; tag=$1$(echo "${@:2}" | tr -d ' -' )
  CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_ft.py predict --ckpt ../ckpt/dream_lora/final --inp data/clean_more/test.jsonl \
    --out ../preds/dream_lora.$tag.test.jsonl --mode $cfg
  $PY evaluate.py ../preds/dream_lora.$tag.test.jsonl
done
cd ../drafter
for m in draft mask; do
  CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev100.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
    --reviser dreamft --reviser-ckpt ../ckpt/dream_lora/final --dlm-mode $m --dlm-steps 8 --K 2 \
    --out ../stream/dev100_v4kd_k4_dreamft_$m.jsonl
done
$PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_diffA17.jsonl ../stream/dev100_v4kd_k4_llm8b.jsonl \
  ../stream/dev100_v4kd_k4_dreamzs.jsonl ../stream/dev100_v4kd_k4_dreamft_draft.jsonl ../stream/dev100_v4kd_k4_dreamft_mask.jsonl ../stream/dev100_v4kd_k8_none.jsonl
echo DREAMFT_DONE
