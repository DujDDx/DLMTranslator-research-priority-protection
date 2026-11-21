#!/bin/bash
# Reviser v2 ablations on SDAR-4B (GPU0): wait for >= NCH label chunks, join, train {E-only, full}, stream-eval dev200 (nllbwk k=4).
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../.venv/bin/python; NCH=${NCH:-20}
cd /mnt/hdd2/workspace/translate/reviser
while [ $(ls ../labels/nllbwk_qw38/train/chunk*.jsonl 2>/dev/null | wc -l) -lt $NCH ]; do sleep 300; done
$PY dream_edit2.py join --labels ../labels/nllbwk_qw38/train --evidence data/nllbwk_raw/evidence.jsonl --out data/v2 --n-dev 1000
[ -f ../stream/dev200_nllbwk_k4_edit_sdar4_th0.4.jsonl ] || (cd ../drafter && DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 \
    --reviser dreamedit --reviser-ckpt ../ckpt/edit_sdar4/final --th 0.4 --out ../stream/dev200_nllbwk_k4_edit_sdar4_th0.4.jsonl > ../logs/e2e_v1_sdar4_nllbwk.log 2>&1)
for CFG in "E:none" "full:all"; do
  N=${CFG%%:*}; U=${CFG##*:}; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N
  mkdir -p $O; ln -sfn $O ../ckpt/v2_sdar4_$N
  [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py train --data data/v2 --init ../ckpt/edit_sdar4/final \
      --out $O --use $U --max-mem 14GiB > ../logs/train_v2_sdar4_$N.log 2>&1
  [ -f $O/final/v2.pt ] || { echo "TRAIN_FAIL $N"; continue; }
  DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py predict --ckpt $O/final --inp data/v2/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl > ../logs/pred_v2_sdar4_$N.log 2>&1
  (cd ../drafter && DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 \
      --reviser v2 --reviser-ckpt $O/final --th 0.4 --out ../stream/dev200_nllbwk_k4_v2sdar4_$N.jsonl > ../logs/e2e_v2_sdar4_$N.log 2>&1)
done
echo V2_DONE
