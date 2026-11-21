#!/bin/bash
# usage: sweep.sh <adapter> <tag> : streaming wait-k sweep on dev100 (no reviser) + metrics
cd /mnt/hdd2/workspace/translate/drafter
A=$1; T=$2; outs=""
for k in 4 8 16 1000; do
  o=../stream/dev100_${T}_k${k}_none.jsonl; outs="$outs $o"
  HF_ENDPOINT=https://hf-mirror.com ../.venv/bin/python stream.py --test data/dev100.jsonl --adapter $A --k $k --out $o || exit 1
done
../.venv/bin/python stream_metrics.py $outs
