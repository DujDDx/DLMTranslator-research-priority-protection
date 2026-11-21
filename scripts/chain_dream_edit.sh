#!/bin/bash
# detect-then-infill Dream reviser: train, dev threshold sweep, test eval, e2e k=4 dev100
cd /mnt/hdd2/workspace/translate/reviser
export HF_ENDPOINT=https://hf-mirror.com
PY=../.venv/bin/python
mkdir -p /mnt/hdd5/workspace/translate/ckpt/dream_edit; ln -sfn /mnt/hdd5/workspace/translate/ckpt/dream_edit ../ckpt/dream_edit
CK=../ckpt/dream_edit/final
[ -f $CK/head.pt ] || CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py train --data data/clean_more --out ../ckpt/dream_edit
for th in 0.3 0.5 0.7; do
  CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py predict --ckpt $CK --inp data/clean_more/dev.jsonl --out ../preds/dream_edit.th$th.dev.jsonl --th $th
  $PY evaluate.py ../preds/dream_edit.th$th.dev.jsonl | grep -E "^==|^fix|^keep|^ALL"
done
BEST=$($PY -c "
import json
r={th:json.load(open(f'../preds/dream_edit.th{th}.dev.scores.json'))['raw']['ALL']['residual_edit_ratio'] for th in ['0.3','0.5','0.7']}
print(min(r,key=r.get))")
echo "BEST_TH $BEST"
CUDA_VISIBLE_DEVICES=0,1,2 $PY dream_edit.py predict --ckpt $CK --inp data/clean_more/test.jsonl --out ../preds/dream_edit.th$BEST.test.jsonl --th $BEST
$PY evaluate.py ../preds/dream_edit.th$BEST.test.jsonl
cd ../drafter
CUDA_VISIBLE_DEVICES=0,1,2 $PY stream.py --test data/dev100.jsonl --adapter ../ckpt/drafter_lora_v4kd/adapter --k 4 \
  --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit/final --th $BEST --out ../stream/dev100_v4kd_k4_dreamedit.jsonl
$PY stream_metrics.py ../stream/dev100_v4kd_k4_none.jsonl ../stream/dev100_v4kd_k4_diffA17.jsonl ../stream/dev100_v4kd_k4_llm8b.jsonl \
  ../stream/dev100_v4kd_k4_dreamft_draft.jsonl ../stream/dev100_v4kd_k4_dreamft_mask.jsonl ../stream/dev100_v4kd_k4_dreamedit.jsonl ../stream/dev100_v4kd_k8_none.jsonl
echo DREAMEDIT_DONE
