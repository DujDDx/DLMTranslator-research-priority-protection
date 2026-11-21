#!/bin/bash
# after dev200 enc-dec grid: test500 for enc-dec drafters (k4 none / Dream th0.4), then regenerate split tables
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
until grep -q ENCDEC2_DONE ../logs/chain_encdec2.out; do sleep 60; done
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
for M in opus nllb; do P=../models/$([ $M = opus ] && echo opus-mt-zh-en || echo nllb-200-distilled-600M)
  [ -s ../stream/test500_${M}_k4_none.jsonl ] || CUDA_VISIBLE_DEVICES=1 $PY stream.py --test data/test.jsonl --encdec $P --k 4 --out ../stream/test500_${M}_k4_none.jsonl > ../logs/t500_${M}_none.log 2>&1
  [ -s ../stream/test500_${M}_k4_dream3_th0.4.jsonl ] || CUDA_VISIBLE_DEVICES=1,2 $PY stream.py --test data/test.jsonl --encdec $P --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4 --out ../stream/test500_${M}_k4_dream3_th0.4.jsonl > ../logs/t500_${M}_dream3.log 2>&1
done
$PY stream_metrics.py ../stream/dev200_{opus,nllb}_k?_*.jsonl ../stream/test500_*.jsonl > /dev/null
for S in dev200 test500; do $PY summarize_arch.py $S > ../results/${S}_by_arch.md; done
cat ../results/dev200_by_arch.md ../results/test500_by_arch.md
echo ENCDEC3_DONE
