#!/bin/bash
# after the clean reviser chain frees GPUs 1,2: teacher (Qwen3-8B) KD translations for the drafter
cd /mnt/hdd2/workspace/translate
until grep -q CHAIN_DONE logs/chain_clean2.log && grep -q AR_DONE logs/clean_ar2.log; do sleep 60; done
NO_WAIT=1 reviser/run_when_idle.sh 1,2 3 -- .venv/bin/python drafter/kd_translate.py --inp drafter/data/dev100.jsonl \
  --outdir kd/dev100_qwen3_8b --model models/Qwen3-8B --chunk 100 --bs 32
NO_WAIT=1 reviser/run_when_idle.sh 1,2 3 -- .venv/bin/python drafter/kd_translate.py --inp drafter/data/train_zh60k.txt \
  --outdir kd/train60k_qwen3_8b --model models/Qwen3-8B --chunk 2000 --bs 32
cat kd/train60k_qwen3_8b/chunk*.jsonl > kd/train60k_qwen3_8b.jsonl
.venv/bin/python drafter/build_prefix_data.py --kd kd/train60k_qwen3_8b.jsonl --train-name train_kd.jsonl
echo KD_CHAIN_DONE
