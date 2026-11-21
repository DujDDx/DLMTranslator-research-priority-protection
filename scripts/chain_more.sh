#!/bin/bash
# GPU0: diffusion reviser on 87k clean windows (wmt18 + train12), then test predictions
cd /mnt/hdd2/workspace/translate/reviser
C="--canvas aligned --gap 2 --tail 8"
NO_WAIT=1 ./run_when_idle.sh 0 3 -- ../.venv/bin/python diff_reviser.py train $C --data data/clean_more \
  --model ../models/Qwen3-0.6B-diffusion-mdlm --out ../ckpt/diffA_more --epochs 2 --bs 4 --accum 4 --fp16 --save-every 1000 || exit 1
for K in 2 4; do
  CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python diff_reviser.py predict $C --ckpt ../ckpt/diffA_more --inp data/clean_wmt18/test.jsonl --out ../preds/diffA_more.K$K.test.jsonl --K $K
done
../.venv/bin/python evaluate.py ../preds/diffA_more.K*.test.jsonl ../preds/diffA_clean.K*.test.jsonl ../preds/ar_clean.test.jsonl | grep -E "^==|^fix|^keep |^ALL"
echo MORE_DONE
