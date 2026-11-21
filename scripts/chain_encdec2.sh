#!/bin/bash
# enc-dec drafters on the same grid as decoder-only (dev200): k sweep, Dream-7B th0.4 at k2/4/6, Fast-dLLM th0.4 at k4
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
run() { G=$1; D=$2; O=$3; shift 3; [ -s ../stream/dev200_$O.jsonl ] || DLM=$D CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl "$@" --out ../stream/dev200_$O.jsonl > ../logs/ed2_$O.log 2>&1; }
for M in opus nllb; do P=../models/$([ $M = opus ] && echo opus-mt-zh-en || echo nllb-200-distilled-600M)
  for K in 2 6 8; do run 1 dream ${M}_k${K}_none --encdec $P --k $K; done
  run 1 fastdllm ${M}_k4_fdl_th0.4 --encdec $P --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4
done
for K in 4 2 6; do for M in opus nllb; do P=../models/$([ $M = opus ] && echo opus-mt-zh-en || echo nllb-200-distilled-600M)
  run 1,2 dream ${M}_k${K}_dream3_th0.4 --encdec $P --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4
done; done
echo ENCDEC2_DONE
