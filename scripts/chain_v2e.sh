#!/bin/bash
# GPU1: SDAR v2-A + nodrop.  GPU2: SDAR v2-A + nodrop + NULL loss weight 0.3.  (compare with Afull on GPU0)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
run() {  # gpu name extra-train-args...
  G=$1; N=$2; shift 2
  O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N
  cd $R; [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY dream_edit2.py train --data data/v2full --init ../ckpt/edit_sdar4/final \
      --out $O --use ev,cov,fpw --max-mem 14GiB "$@" > ../logs/train_v2_sdar4_$N.log 2>&1
  [ -f $O/final/v2.pt ] || { echo TRAIN_FAIL_$N; return; }
  cd $R; DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY dream_edit2.py predict --ckpt $O/final --inp data/v2full/dev.jsonl --out ../preds/v2_sdar4_$N.dev.jsonl --th 0.6 > ../logs/pred_v2_sdar4_$N.log 2>&1
  cd $D; for TH in 0.6 0.7; do F=dev200_nllbwk_k4_v2sdar4_${N}_th$TH
    [ -f ../stream/$F.jsonl ] && [ $(wc -l < ../stream/$F.jsonl) -ge 200 ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_$N/final --th $TH --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
  done; echo DONE_$N
}
run 1 Afix --nodrop &
run 2 Afixw --nodrop --w-null 0.3 &
wait
echo V2E_DONE
