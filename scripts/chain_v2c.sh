#!/bin/bash
# GPU1+2: Dream-7B v2-A on all labels.  GPU0: dev200 comparison grid + SDAR A+sc.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
cd $R
[ -f data/v2full/train.jsonl ] || $PY dream_edit2.py join --labels ../labels/nllbwk_qw38/train --evidence data/nllbwk_raw/evidence.jsonl --out data/v2full --n-dev 1000
( O=/mnt/hdd5/workspace/translate/ckpt/v2_dream_A; mkdir -p $O; ln -sfn $O ../ckpt/v2_dream_A
  [ -f $O/final/v2.pt ] || DLM=dream CUDA_VISIBLE_DEVICES=1,2 $PY dream_edit2.py train --data data/v2full --init ../ckpt/dream_edit3/final \
     --out $O --use ev,cov,fpw --lr 5e-5 --bs 4 --accum 4 --max-mem 13GiB > ../logs/train_v2_dream_A.log 2>&1
  echo "DREAM_TRAIN_END" ) &
cd $D
st() {  # out-name args...  (skips if output complete)
  N=$1; shift
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge 200 ] && return
  CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/dev.jsonl "$@" --out ../stream/$N.jsonl > ../logs/$N.log 2>&1
}
# small NLLB jobs in parallel with the reviser jobs (GPU0 has room for ~2 GB extra)
( for M in 3 5 8; do st dev200_nllboff_ssbd_m$M --encdec ../ckpt/nllb_off --policy ssbd --mask $M --beta 0.2; done
  for K in 8 10 12; do st dev200_nllbwk_k${K}_none --encdec ../ckpt/nllb_waitk --k $K; done ) &
CK=../ckpt/v2_sdar4_A/final
for TH in 0.7 0.8; do DLM=sdar4 st dev200_nllbwk_k4_v2sdar4_A_th$TH --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th $TH; done
for K in 2 6 8; do DLM=sdar4 st dev200_nllbwk_k${K}_v2sdar4_A_th0.6 --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th 0.6; done
wait %2 2>/dev/null
cd $R
O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_Asc; mkdir -p $O; ln -sfn $O ../ckpt/v2_sdar4_Asc
[ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py train --data data/v2 --init ../ckpt/edit_sdar4/final --out $O --use ev,cov,fpw,sc --max-mem 14GiB > ../logs/train_v2_sdar4_Asc.log 2>&1
cd $D; for TH in 0.6; do DLM=sdar4 st dev200_nllbwk_k4_v2sdar4_Asc_th$TH --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Asc/final --th $TH; done
echo GPU0_DONE
wait
echo V2C_DONE
