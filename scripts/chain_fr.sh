#!/bin/bash
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
CK=../ckpt/v2_sdar4_Afixw/final
run() { local G=$1 K=$2 TH=$3; local F=dev200_nllbwk_k${K}_v2sdar4_Afixw_th${TH}_fr
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th $TH --final-rev --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; }
( run 0 4 0.6; run 0 4 0.7; echo G0 ) &
( run 2 6 0.6; run 2 2 0.6; echo G2 ) &
wait; echo FR_DONE
