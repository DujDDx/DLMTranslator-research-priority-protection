#!/bin/bash
cd /mnt/hdd2/workspace/translate/reviser
PY=../.venv/bin/python
d() { D=$1; G=$2; N=edit_$D
  DLM=$D CUDA_VISIBLE_DEVICES=$G $PY diag_edit.py ../ckpt/$N/final 2>&1 | grep -E "^detect|^oracle" | sed "s/^/$N /"
  DLM=$D CUDA_VISIBLE_DEVICES=$G $PY dream_edit.py predict --ckpt ../ckpt/$N/final --inp data/clean_more/test.jsonl --out ../preds/$N.th0.5.test.jsonl --th 0.5 > /dev/null 2>&1
  $PY evaluate.py ../preds/$N.th0.5.test.jsonl | grep -E "^==|^ALL"; }
d fastdllm 0 > ../logs/diag_fastdllm.txt &
d sdar1.7 1 > ../logs/diag_sdar.txt &
wait
CUDA_VISIBLE_DEVICES=0,1,2 $PY diag_edit.py ../ckpt/dream_edit3/final 2>&1 | grep -E "^detect|^oracle" | sed "s/^/dream_edit3 /"
CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py predict --ckpt ../ckpt/dream_edit3/final --inp data/clean_more/test.jsonl --out ../preds/dream_edit3.th0.5.test.jsonl --th 0.5 > /dev/null 2>&1
$PY evaluate.py ../preds/dream_edit3.th0.5.test.jsonl | grep -E "^==|^ALL"
cat ../logs/diag_fastdllm.txt ../logs/diag_sdar.txt
echo DIAG_DONE
