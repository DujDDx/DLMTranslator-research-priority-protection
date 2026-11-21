#!/bin/bash
# GPU2: extra 1000 unseen newstest2018 sentences (x1k): SSBD m3/m5/m8 + drafter-only k8 in parallel; Afixw k4/k6 th0.6 sequential.
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
st() { N=$1; shift; [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge 1000 ] && return
  CUDA_VISIBLE_DEVICES=2 $PY stream.py --test data/wmt18x1k.jsonl "$@" --out ../stream/$N.jsonl > ../logs/$N.log 2>&1; }
( for M in 3 5 8; do st x1k_nllboff_ssbd_m$M --encdec ../ckpt/nllb_off --policy ssbd --mask $M --beta 0.2; done
  st x1k_nllbwk_k8_none --encdec ../ckpt/nllb_waitk --k 8 ) &
CK=../ckpt/v2_sdar4_Afixw/final
for K in 4 6; do DLM=sdar4 st x1k_nllbwk_k${K}_v2sdar4_Afixw_th0.6 --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt $CK --th 0.6; done
wait
CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python comet_score.py ../stream/x1k_*.jsonl > ../logs/comet_x1k.log 2>&1
echo V2K_DONE
