#!/bin/bash
# Training-free infill decoding sweep on dev200 (Afixw, k4 th0.7 +final-rev).
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
CK=../ckpt/v2_sdar4_Afixw/final
run() { local G=$1 N=$2; shift 2; local F=dev200_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_$N
  [ -f ../stream/$F.jsonl ] && [ $(wc -l < ../stream/$F.jsonl) -ge 200 ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th 0.7 --final-rev "$@" --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; }
( run 0 slotdd0.9 --rev-dec slotdd --rev-tau 0.9; run 0 slot0.9 --rev-dec slot --rev-tau 0.9 ) &
( run 1 conf0.9 --rev-dec conf --rev-tau 0.9; run 1 slotdd0.7 --rev-dec slotdd --rev-tau 0.7 ) &
( run 2 topkS4 --rev-S 4; run 2 slotdd0.95 --rev-dec slotdd --rev-tau 0.95 ) &
wait
$PY stream_metrics.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw_th0.7_fr*.jsonl > ../logs/dec_metrics.txt 2>&1
$PY ../analysis/artifacts.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw_th0.7_fr*.jsonl ../stream/dev200_nllboff_ssbd_m8.jsonl >> ../logs/dec_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 ../.venv_comet/bin/python comet_score.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw_th0.7_fr*.jsonl ../stream/dev200_nllboff_ssbd_m8.jsonl >> ../logs/dec_metrics.txt 2>&1
echo DEC_DONE
