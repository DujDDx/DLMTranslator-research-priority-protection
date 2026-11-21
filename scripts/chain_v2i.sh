#!/bin/bash
# GPU1: w_null 0.5 (bracket the 0.3 optimum; 0.1 collapsed).  GPU2: COMET for th0.5 + test500 ablation rows (Afull, Afix).
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
st() { G=$1; T=$2; N=$3; CK=$4; K=$5; TH=$6; n=$(wc -l < $D/data/$T.jsonl); cd $D
  [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge $n ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th $TH --out ../stream/$N.jsonl > ../logs/$N.log 2>&1; }
( N=Afixw05; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N; cd $R
  [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY dream_edit2.py train --data data/v2full --init ../ckpt/edit_sdar4/final --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.5 > ../logs/train_v2_sdar4_$N.log 2>&1
  if [ -f $O/final/v2.pt ]; then cd $R; DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY dream_edit2.py predict --ckpt $O/final --inp data/v2full/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl --th 0.6 > ../logs/pred_v2_sdar4_$N.log 2>&1
    st 1 dev dev200_nllbwk_k4_v2sdar4_${N}_th0.6 ../ckpt/v2_sdar4_$N/final 4 0.6; else echo TRAIN_FAIL_$N; fi
  echo G1_DONE ) &
( cd $D; S=../stream/test500_nllbwk_
  CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python comet_score.py ${S}k4_v2sdar4_Afixw_th0.5.jsonl ${S}k6_v2sdar4_Afixw_th0.5.jsonl > ../logs/comet_test500_b.log 2>&1
  st 2 test test500_nllbwk_k4_v2sdar4_Afull_th0.6 ../ckpt/v2_sdar4_Afull/final 4 0.6
  st 2 test test500_nllbwk_k4_v2sdar4_Afix_th0.6 ../ckpt/v2_sdar4_Afix/final 4 0.6
  cd $D; CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python comet_score.py ${S}k4_v2sdar4_Afull_th0.6.jsonl ${S}k4_v2sdar4_Afix_th0.6.jsonl > ../logs/comet_test500_c.log 2>&1
  echo G2_DONE ) &
wait; echo V2I_DONE
