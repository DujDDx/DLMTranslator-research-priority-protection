#!/bin/bash
# GPU0: SDAR-1.7B v2 Afixw (model-size row / on-device option), then Afixw2 th0.7.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
st() { M=$1; T=$2; N=$3; CK=$4; K=$5; TH=$6; n=$(wc -l < $D/data/$T.jsonl); cd $D
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge $n ] && return
  DLM=$M CUDA_VISIBLE_DEVICES=0 $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th $TH --out ../stream/$N.jsonl > ../logs/$N.log 2>&1; }
st sdar4 dev dev200_nllbwk_k4_v2sdar4_Afixw2_th0.7 ../ckpt/v2_sdar4_Afixw2/final 4 0.7
N=v2_sdar17_Afixw; O=/mnt/hdd5/workspace/translate/ckpt/$N; mkdir -p $O; ln -sfn $O $R/../ckpt/$N; cd $R
[ -f $O/final/v2.pt ] || DLM=sdar1.7 CUDA_VISIBLE_DEVICES=0 $PY dream_edit2.py train --data data/v2full --init ../ckpt/edit_sdar1.7/final --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.3 > ../logs/train_$N.log 2>&1
if [ -f $O/final/v2.pt ]; then
  for TH in 0.5 0.6; do st sdar1.7 dev dev200_nllbwk_k4_${N}_th$TH ../ckpt/$N/final 4 $TH; done
  st sdar1.7 test test500_nllbwk_k4_${N}_th0.5 ../ckpt/$N/final 4 0.5
else echo TRAIN_FAIL_$N; fi
echo V2J_DONE
