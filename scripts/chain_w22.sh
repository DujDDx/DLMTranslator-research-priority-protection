#!/bin/bash
# Out-of-domain generalization: WMT22 zh-en (1000 sents, zh>=15 chars).
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
st() { local G=$1 N=$2; shift 2; [ -f ../stream/$N.jsonl ] && [ $(wc -l < ../stream/$N.jsonl) -ge 1000 ] && return
  CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/wmt22_1k.jsonl "$@" --out ../stream/$N.jsonl > ../logs/$N.log 2>&1; }
CK=../ckpt/v2_sdar4_Afixw/final
R="--encdec ../ckpt/nllb_waitk --reviser v2 --reviser-ckpt $CK"
( DLM=sdar4 st 0 w22_nllbwk_k4_v2sdar4_Afixw_th0.7_fr $R --k 4 --th 0.7 --final-rev
  DLM=sdar4 st 0 w22_nllbwk_k6_v2sdar4_Afixw_th0.6_fr $R --k 6 --th 0.6 --final-rev ) &
( DLM=sdar4 st 1 w22_nllbwk_k4_v2sdar4_Afixw_th0.6 $R --k 4 --th 0.6
  st 1 w22_nllbwk_k8_none --encdec ../ckpt/nllb_waitk --k 8 ) &
( st 2 w22_nllboff_ssbd_m8 --encdec ../ckpt/nllb_off --policy ssbd --mask 8 --beta 0.2 ) &
( st 2 w22_nllboff_ssbd_m3 --encdec ../ckpt/nllb_off --policy ssbd --mask 3 --beta 0.2 ) &
wait
CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python comet_score.py ../stream/w22_*.jsonl > ../logs/comet_w22.log 2>&1
echo W22_DONE
