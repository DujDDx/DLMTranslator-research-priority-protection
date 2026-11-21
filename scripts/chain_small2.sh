#!/bin/bash
# small-DLM round 2: (a) Fast-dLLM 2nd epoch ; (b) distill Dream-7B detect probs into Fast-dLLM
cd /mnt/hdd2/workspace/translate/reviser
PY=../.venv/bin/python
mk() { mkdir -p /mnt/hdd5/workspace/translate/ckpt/$1; ln -sfn /mnt/hdd5/workspace/translate/ckpt/$1 ../ckpt/$1; }
ev() { D=$1; G=$2; N=$3
  DLM=$D CUDA_VISIBLE_DEVICES=$G $PY diag_edit.py ../ckpt/$N/final 2>&1 | grep -E "^detect|^oracle" | sed "s/^/$N /"
  cd ../drafter
  for TH in 0.4 0.5; do
    DLM=$D CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
      --reviser dreamedit --reviser-ckpt ../ckpt/$N/final --th $TH --out ../stream/dev200_v4kd_k4_${N}_th$TH.jsonl > ../logs/e2e_${N}_th$TH.log 2>&1
  done; cd ../reviser; }
( mk edit_fastdllm_e2
  [ -f ../ckpt/edit_fastdllm_e2/final/head.pt ] || DLM=fastdllm CUDA_VISIBLE_DEVICES=0 $PY dream_edit.py train --data data/clean_more --out ../ckpt/edit_fastdllm_e2 --lr 1e-4 --init ../ckpt/edit_fastdllm/final --seed 1 > ../logs/train_edit_fastdllm_e2.log 2>&1
  ev fastdllm 0 edit_fastdllm_e2 > ../logs/ev_fastdllm_e2.txt ) &
( [ -s data/clean_more_teacher/train.jsonl ] && [ $(wc -l < data/clean_more_teacher/train.jsonl) -eq $(wc -l < data/clean_more/train.jsonl) ] || \
    CUDA_VISIBLE_DEVICES=1,2 $PY dream_edit.py predict --ckpt ../ckpt/dream_edit3/final --inp data/clean_more/train.jsonl --out data/clean_more_teacher/train.jsonl --dump-probs > ../logs/dump_teacher.log 2>&1
  echo TEACHER_DUMPED
  mk edit_fastdllm_kd
  [ -f ../ckpt/edit_fastdllm_kd/final/head.pt ] || DLM=fastdllm CUDA_VISIBLE_DEVICES=1 $PY dream_edit.py train --data data/clean_more_teacher --out ../ckpt/edit_fastdllm_kd --lr 2e-4 --alpha 0.5 > ../logs/train_edit_fastdllm_kd.log 2>&1
  ev fastdllm 1 edit_fastdllm_kd > ../logs/ev_fastdllm_kd.txt ) &
wait
cat ../logs/ev_fastdllm_e2.txt ../logs/ev_fastdllm_kd.txt
cd ../drafter
$PY stream_metrics.py ../stream/dev200_v4kd_k4_none.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.[45].jsonl ../stream/dev200_v4kd_k4_edit_fastdllm*_th0.[45].jsonl
echo SMALL2_DONE
