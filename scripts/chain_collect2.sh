#!/bin/bash
# GPU1: collect reviser windows from drafter v4kd streaming runs; then GPUs 1,2: annotate them with Qwen3-8B
cd /mnt/hdd2/workspace/translate
NO_WAIT=1 reviser/run_when_idle.sh 1 3 -- .venv/bin/python drafter/collect.py --src drafter/data/collect12k.zh \
  --adapter ckpt/drafter_lora_v4kd/adapter --out collect/v4kd_windows.jsonl --ks 2,4,6 --per-sent 6 --tag v4kd --bs 192 || exit 1
(cd reviser && NO_WAIT=1 ./run_when_idle.sh 1,2 3 -- ../.venv/bin/python annotate.py --inp ../collect/v4kd_windows.jsonl \
   --outdir ../labels/v4kd_8b/train --model ../models/Qwen3-8B --chunk 1000 --bs 12 --max-mem 9GiB) || exit 1
echo COLLECT_DONE
