#!/bin/bash
# v2 component ablations (SDAR-4B, data/v2 40k): A on GPU0 now; AB / AC on GPU1 / GPU2 once labeling is done.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../.venv/bin/python
cd /mnt/hdd2/workspace/translate/reviser
run() {  # name use gpu
  N=$1; U=$2; G=$3; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N
  mkdir -p $O; ln -sfn $O ../ckpt/v2_sdar4_$N
  [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY dream_edit2.py train --data data/v2 --init ../ckpt/edit_sdar4/final \
      --out $O --use $U --max-mem 14GiB > ../logs/train_v2_sdar4_$N.log 2>&1
  [ -f $O/final/v2.pt ] || { echo "TRAIN_FAIL $N"; return; }
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY dream_edit2.py predict --ckpt $O/final --inp data/v2/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl > ../logs/pred_v2_sdar4_$N.log 2>&1
  for TH in 0.4 0.6; do
    (cd ../drafter && DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 \
      --reviser v2 --reviser-ckpt $O/final --th $TH --out ../stream/dev200_nllbwk_k4_v2sdar4_${N}_th$TH.jsonl > ../logs/e2e_v2_sdar4_${N}_th$TH.log 2>&1)
  done
  echo "DONE $N"
}
run A ev,cov,fpw 0 &
until grep -q ANNOT_DONE ../logs/annot_nllbwk.out; do sleep 120; done
kill $(pgrep -u $USER -x llama-server); sleep 20
run AB ev,cov,fpw,anchor,sm 1 &
sleep 90
run AC ev,cov,fpw,len 2 &
# E-only at a stricter threshold (flicker trade-off)
(cd ../drafter && DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 \
  --reviser-ckpt ../ckpt/v2_sdar4_E/final --th 0.6 --out ../stream/dev200_nllbwk_k4_v2sdar4_E_th0.6.jsonl > ../logs/e2e_v2_sdar4_E_th0.6.log 2>&1)
wait
echo V2B_DONE
