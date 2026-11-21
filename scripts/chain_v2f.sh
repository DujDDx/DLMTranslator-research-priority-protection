#!/bin/bash
# test500 for Afixw (winner: nodrop + w_null 0.3); GPU1 then trains w_null 0.1 trend point.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
st() {  # gpu set name ckpt k th
  G=$1; T=$2; N=$3; CK=$4; K=$5; TH=$6; n=$(wc -l < $D/data/$T.jsonl); cd $D
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge $n ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th $TH --out ../stream/$N.jsonl > ../logs/$N.log 2>&1
}
CK=../ckpt/v2_sdar4_Afixw/final
( st 0 test test500_nllbwk_k4_v2sdar4_Afixw_th0.6 $CK 4 0.6
  st 0 test test500_nllbwk_k4_v2sdar4_Afixw_th0.7 $CK 4 0.7
  st 0 test test500_nllbwk_k2_v2sdar4_Afixw_th0.6 $CK 2 0.6; echo G0_DONE ) &
( until grep -q DONE_Afixw ../logs/chain_v2e.out; do sleep 60; done
  st 2 test test500_nllbwk_k6_v2sdar4_Afixw_th0.6 $CK 6 0.6
  st 2 test test500_nllbwk_k8_v2sdar4_Afixw_th0.6 $CK 8 0.6; echo G2_DONE ) &
( until grep -q DONE_Afix$ ../logs/chain_v2e.out; do sleep 60; done
  N=Afixw01; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N; cd $R
  [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY dream_edit2.py train --data data/v2full --init ../ckpt/edit_sdar4/final --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.1 > ../logs/train_v2_sdar4_$N.log 2>&1
  if [ -f $O/final/v2.pt ]; then cd $R; DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY dream_edit2.py predict --ckpt $O/final --inp data/v2full/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl --th 0.6 > ../logs/pred_v2_sdar4_$N.log 2>&1
    st 1 dev dev200_nllbwk_k4_v2sdar4_${N}_th0.6 ../ckpt/v2_sdar4_$N/final 4 0.6; else echo TRAIN_FAIL_$N; fi
  echo G1_DONE ) &
wait; echo V2F_DONE
