#!/bin/bash
# split collection: A (GPU1, running, pid 2631540) stops once it passes sentence 6000; B (GPU2) does 6000..11999.
# then merge and annotate with Qwen3-8B on GPUs 1,2
cd /mnt/hdd2/workspace/translate
CUDA_VISIBLE_DEVICES=2 .venv/bin/python drafter/collect.py --src drafter/data/collect12k_b.zh \
  --adapter ckpt/drafter_lora_v4kd/adapter --out collect/v4kd_windows_b.jsonl --ks 2,4,6 --per-sent 6 --tag v4kdB --bs 192 --seed 1 &
B=$!
until .venv/bin/python -c "
import json,sys
m=max(json.loads(l)['sent_idx'] for l in open('collect/v4kd_windows.jsonl'))
sys.exit(0 if m>=5999 else 1)"; do sleep 60; done
pkill -f "run_when_idle.sh 1 3"; kill 2631540
wait $B || exit 1
.venv/bin/python -c "
import json
with open('collect/v4kd_windows_all.jsonl','w') as f:
    for l in open('collect/v4kd_windows.jsonl'):
        if json.loads(l)['sent_idx']<6000: f.write(l)
    for l in open('collect/v4kd_windows_b.jsonl'): f.write(l)
"
wc -l collect/v4kd_windows_all.jsonl
(cd reviser && NO_WAIT=1 ./run_when_idle.sh 1,2 3 -- ../.venv/bin/python annotate.py --inp ../collect/v4kd_windows_all.jsonl \
   --outdir ../labels/v4kd_8b/train --model ../models/Qwen3-8B --chunk 1000 --bs 12 --max-mem 9GiB) || exit 1
echo COLLECT_DONE
