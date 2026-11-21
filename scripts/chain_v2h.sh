#!/bin/bash
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
for K in 4 6; do N=test500_nllbwk_k${K}_v2sdar4_Afixw_th0.5
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge 500 ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=2 $PY stream.py --test data/test.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixw/final --th 0.5 --out ../stream/$N.jsonl > ../logs/$N.log 2>&1
done; echo V2H_DONE
