#!/bin/bash
# 1) opus-mt pilot (alone / + Dream reviser) ; 2) detect-then-infill training on small DLMs ; 3) dev200 e2e
cd /mnt/hdd2/workspace/translate/drafter
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R3="--reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.5"
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev.jsonl --encdec ../models/opus-mt-zh-en --k 4 --out ../stream/dev200_opus_k4_none.jsonl > ../logs/encdec_opus_k4_none.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev.jsonl --encdec ../models/opus-mt-zh-en --k 4 $R3 --out ../stream/dev200_opus_k4_dream_edit3_th0.5.jsonl > ../logs/encdec_opus_k4_dream_edit3_th0.5.log 2>&1
$PY stream_metrics.py ../stream/dev200_v4kd_k4_none.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.5.jsonl ../stream/dev200_nllb_*.jsonl ../stream/dev200_opus_*.jsonl
echo OPUS_DONE
cd ../reviser
tr() { D=$1; G=$2; N=edit_$D
  mkdir -p /mnt/hdd5/workspace/translate/ckpt/$N; ln -sfn /mnt/hdd5/workspace/translate/ckpt/$N ../ckpt/$N
  [ -f ../ckpt/$N/final/head.pt ] || DLM=$D CUDA_VISIBLE_DEVICES=$G $PY dream_edit.py train --data data/clean_more --out ../ckpt/$N --lr 2e-4 > ../logs/train_$N.log 2>&1
  cd ../drafter
  for TH in 0.5 0.4 0.6; do
    DLM=$D CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
      --reviser dreamedit --reviser-ckpt ../ckpt/$N/final --th $TH --out ../stream/dev200_v4kd_k4_${N}_th$TH.jsonl > ../logs/e2e_${N}_th$TH.log 2>&1
  done; cd ../reviser; }
# drafter + reviser share one GPU here (DreamEditReviser skips GPU0 only when >1 GPU visible)
tr fastdllm 0 &
tr sdar1.7 1 &
wait
cd ../drafter
$PY stream_metrics.py ../stream/dev200_v4kd_k4_none.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.*.jsonl ../stream/dev200_v4kd_k4_edit_*.jsonl
echo SMALL_DONE
