#!/bin/bash
# GPU0: Afixw 2nd epoch (seed 1, lower lr).  GPU2: Afixw inference knobs on dev200.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
st() {  # gpu name ckpt k th extra...
  G=$1; N=$2; CK=$3; K=$4; TH=$5; shift 5; cd $D
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge 200 ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th $TH "$@" --out ../stream/$N.jsonl > ../logs/$N.log 2>&1
}
CK=../ckpt/v2_sdar4_Afixw/final
( N=Afixw2; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N; cd $R
  [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py train --data data/v2full --init ../ckpt/v2_sdar4_Afixw/final --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.3 --lr 5e-5 --lr-new 5e-4 --seed 1 > ../logs/train_v2_sdar4_$N.log 2>&1
  if [ -f $O/final/v2.pt ]; then cd $R; DLM=sdar4 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py predict --ckpt $O/final --inp data/v2full/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl --th 0.6 > ../logs/pred_v2_sdar4_$N.log 2>&1
    for TH in 0.6 0.7; do st 0 dev200_nllbwk_k4_v2sdar4_${N}_th$TH ../ckpt/v2_sdar4_$N/final 4 $TH; done; else echo TRAIN_FAIL_$N; fi
  echo G0_DONE ) &
( st 2 dev200_nllbwk_k4_v2sdar4_Afixw_th0.5 $CK 4 0.5
  st 2 dev200_nllbwk_k4_v2sdar4_Afixw_th0.6_nb0.5 $CK 4 0.6 --null-bias 0.5
  st 2 dev200_nllbwk_k4_v2sdar4_Afixw_th0.7_nb1 $CK 4 0.7 --null-bias 1.0
  st 2 dev200_nllbwk_k6_v2sdar4_Afixw_th0.7 $CK 6 0.7
  echo G2_DONE ) &
wait; echo V2G_DONE
