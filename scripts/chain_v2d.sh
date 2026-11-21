#!/bin/bash
# GPU0: test500 SDAR v2-A grid, then SDAR v2-A on all 75k labels.  GPU1+2: Dream v2-A eval after its training.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
st() {  # gpus set-name out-name args...
  G=$1; T=$2; N=$3; shift 3; n=$(wc -l < data/$T.jsonl)
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge $n ] && return
  CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl "$@" --out ../stream/$N.jsonl > ../logs/$N.log 2>&1
}
cd $D
( until grep -q DREAM_TRAIN_END ../logs/chain_v2c.out; do sleep 60; done
  CK=../ckpt/v2_dream_A/final
  if [ -f $CK/v2.pt ]; then
    for TH in 0.6 0.7; do DLM=dream st 1,2 dev dev200_nllbwk_k4_v2dream_A_th$TH --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th $TH; done
    for K in 4 2 6; do DLM=dream st 1,2 test test500_nllbwk_k${K}_v2dream_A_th0.6 --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th 0.6; done
    DLM=dream st 1,2 test test500_nllbwk_k4_v2dream_A_th0.7 --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th 0.7
  else echo DREAM_TRAIN_FAIL; fi
  echo DREAM_EVAL_DONE ) &
CK=../ckpt/v2_sdar4_A/final
DLM=sdar4 st 0 test test500_nllbwk_k4_v2sdar4_A_th0.6 --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th 0.6
DLM=sdar4 st 0 test test500_nllbwk_k4_v2sdar4_A_th0.7 --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th 0.7
for K in 2 6; do DLM=sdar4 st 0 test test500_nllbwk_k${K}_v2sdar4_A_th0.6 --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th 0.6; done
echo SDAR_TEST_DONE
cd $R
O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_Afull; mkdir -p $O; ln -sfn $O ../ckpt/v2_sdar4_Afull
[ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py train --data data/v2full --init ../ckpt/edit_sdar4/final --out $O --use ev,cov,fpw --max-mem 14GiB > ../logs/train_v2_sdar4_Afull.log 2>&1
cd $D
if [ -f $O/final/v2.pt ]; then
  for TH in 0.6 0.7; do DLM=sdar4 st 0 dev dev200_nllbwk_k4_v2sdar4_Afull_th$TH --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afull/final --th $TH; done
else echo TRAIN_FAIL_Afull; fi
echo GPU0_DONE
wait
echo V2D_DONE
