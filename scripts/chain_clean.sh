#!/bin/bash
# after de-risk annotation: build clean data, train diffusion (GPU1) and AR (GPU2) revisers, evaluate on clean test
cd /mnt/hdd2/workspace/translate/reviser
until grep -qE "\] done" ../logs/annotate_derisk.log; do sleep 30; done
../.venv/bin/python use_labels.py --labels ../labels/wmt18_all_8b --out data/clean_wmt18 > ../logs/use_labels.log 2>&1
(NO_WAIT=1 ./run_when_idle.sh 1 2 -- ../.venv/bin/python diff_reviser.py train --canvas aligned --gap 2 --tail 8 \
   --data data/clean_wmt18 --model ../models/Qwen3-0.6B-diffusion-mdlm --out ../ckpt/diffA_clean --epochs 3 --bs 4 --accum 4 --fp16 \
 && NO_WAIT=1 ./run_when_idle.sh 1 2 -- bash -c 'for K in 1 2 4; do ../.venv/bin/python diff_reviser.py predict --canvas aligned --gap 2 --tail 8 --ckpt ../ckpt/diffA_clean --inp data/clean_wmt18/test.jsonl --out ../preds/diffA_clean.K$K.test.jsonl --K $K || exit 1; done') > ../logs/clean_diff.log 2>&1 &
(NO_WAIT=1 ./run_when_idle.sh 2 2 -- ../.venv/bin/python ar_reviser.py train --data data/clean_wmt18 --model ../models/Qwen3-0.6B \
   --out ../ckpt/ar_clean --epochs 3 --bs 4 --accum 4 \
 && NO_WAIT=1 ./run_when_idle.sh 2 2 -- ../.venv/bin/python ar_reviser.py predict --ckpt ../ckpt/ar_clean --inp data/clean_wmt18/test.jsonl --out ../preds/ar_clean.test.jsonl) > ../logs/clean_ar.log 2>&1 &
wait
echo CHAIN_DONE
