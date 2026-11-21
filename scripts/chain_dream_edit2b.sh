#!/bin/bash
# retrain detect-then-infill Dream reviser with lr 1e-4 + spike guard; dev threshold sweep; test; e2e
cd /mnt/hdd2/workspace/translate/reviser
export HF_ENDPOINT=https://hf-mirror.com
PY=../.venv/bin/python
N=dream_edit2
mkdir -p /mnt/hdd5/workspace/translate/ckpt/$N; ln -sfn /mnt/hdd5/workspace/translate/ckpt/$N ../ckpt/$N
CK=../ckpt/$N/final
[ -f $CK/head.pt ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py train --data data/clean_more --out ../ckpt/$N --lr 1e-4 --init ../ckpt/$N/step2000 --start-step 2000
TH="0.6 0.7 0.8 0.9"
for th in $TH; do
  CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py predict --ckpt $CK --inp data/clean_more/dev.jsonl --out ../preds/$N.th$th.dev.jsonl --th $th > /dev/null 2>&1
  $PY evaluate.py ../preds/$N.th$th.dev.jsonl | grep -E "^==|^fix|^ALL"
done
BEST=$($PY -c "
import json
r={th:json.load(open(f'../preds/$N.th{th}.dev.scores.json'))['raw']['ALL']['residual_edit_ratio'] for th in '$TH'.split()}
print(min(r,key=r.get))")
echo "BEST_TH $BEST"
CUDA_VISIBLE_DEVICES=0,1,2 $PY diag_edit.py $CK 2>&1 | grep -E "^detect|^oracle"
CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py predict --ckpt $CK --inp data/clean_more/test.jsonl --out ../preds/$N.th$BEST.test.jsonl --th $BEST > /dev/null 2>&1
$PY evaluate.py ../preds/$N.th$BEST.test.jsonl
cd ../drafter
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev100.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
  --reviser dreamedit --reviser-ckpt ../ckpt/$N/final --th $BEST --out ../stream/dev100_v4kd_k4_$N.jsonl
$PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_diffA17.jsonl ../stream/dev100_v4kd_k4_llm8b.jsonl \
  ../stream/dev100_v4kd_k4_dreamft_mask.jsonl ../stream/dev100_v4kd_k4_$N.jsonl ../stream/dev100_v4kd_k8_none.jsonl
echo EDIT2B_DONE
