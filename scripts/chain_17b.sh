#!/bin/bash
# GPU0: A2D conversion of Qwen3-1.7B as diffusion reviser (LoRA r=128) on 87k clean windows, then test eval
cd /mnt/hdd2/workspace/translate/reviser
C="--canvas aligned --gap 2 --tail 8"
NO_WAIT=1 ./run_when_idle.sh 0 3 -- ../.venv/bin/python diff_reviser.py train $C --data data/clean_more \
  --model ../models/Qwen3-1.7B --tokenizer ../models/Qwen3-0.6B-diffusion-mdlm --init-mask --lora 128 --lr 2e-4 \
  --out ../ckpt/diffA17_lora --epochs 1 --bs 4 --accum 4 --fp16 --save-every 500 || exit 1
for K in 2 4; do
  CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python diff_reviser.py predict $C --ckpt ../ckpt/diffA17_lora --inp data/clean_wmt18/test.jsonl --out ../preds/diffA17_lora.K$K.test.jsonl --K $K
done
../.venv/bin/python evaluate.py ../preds/diffA17_lora.K*.test.jsonl ../preds/diffA_more.K*.test.jsonl | grep -E "^==|^fix|^keep |^ALL"
echo A17_DONE
