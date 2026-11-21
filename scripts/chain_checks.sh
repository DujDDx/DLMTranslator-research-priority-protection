#!/bin/bash
# go/no-go check 2: (1) 8B-as-reviser upper bound e2e k=4 dev100; (2) label consistency
cd /mnt/hdd2/workspace/translate/drafter
export HF_ENDPOINT=https://hf-mirror.com
CUDA_VISIBLE_DEVICES=0,1,2 ../.venv/bin/python stream.py --test data/dev100.jsonl \
  --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 --reviser llm --reviser-ckpt ../models/Qwen3-8B \
  --out ../stream/dev100_v4kd_k4_llm8b.jsonl
../.venv/bin/python stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_diffA17.jsonl ../stream/dev100_v4kd_k4_llm8b.jsonl ../stream/dev100_v4kd_k8_none.jsonl
echo E2E_DONE
cd ../reviser
CUDA_VISIBLE_DEVICES=1,2 ../.venv/bin/python annotate.py --inp ../labels/consist/inp.jsonl --outdir ../labels/consist/s8b_t07_seed1 \
  --model ../models/Qwen3-8B --chunk 1000 --bs 12 --max-mem 9GiB --temp 0.7 --seed 1
CUDA_VISIBLE_DEVICES=0,1,2 ../.venv/bin/python annotate.py --inp ../labels/consist/inp.jsonl --outdir ../labels/consist/g14b \
  --model ../models/Qwen3-14B --chunk 1000 --bs 8 --max-mem 11GiB
echo CHECKS_DONE
