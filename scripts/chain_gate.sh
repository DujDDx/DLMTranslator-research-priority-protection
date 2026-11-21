#!/bin/bash
# GPU0/2: drafter-verified gate on top of slotdd decoding (dev200), then test confirmation of slotdd0.95.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
CK=../ckpt/v2_sdar4_Afixw/final
run() { local G=$1 T=$2 P=$3 N=$4; shift 4; local F=${P}_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_$N
  [ -f ../stream/$F.jsonl ] && [ $(wc -l < ../stream/$F.jsonl) -ge $(wc -l < data/$T.jsonl) ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt $CK --th 0.7 --final-rev "$@" --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; }
( run 0 dev dev200 slotdd0.95_g0.5 --rev-dec slotdd --rev-tau 0.95 --rev-gate 0.5
  run 0 test test500 slotdd0.95 --rev-dec slotdd --rev-tau 0.95 ) &
( run 2 dev dev200 slotdd0.95_g0.2 --rev-dec slotdd --rev-tau 0.95 --rev-gate 0.2
  run 2 wmt18x1k x1k slotdd0.95 --rev-dec slotdd --rev-tau 0.95 ) &
wait
$PY stream_metrics.py ../stream/*_slotdd0.95*.jsonl > ../logs/gate_metrics.txt 2>&1
$PY ../analysis/artifacts.py ../stream/*_slotdd0.95*.jsonl >> ../logs/gate_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py ../stream/*_slotdd0.95*.jsonl 2>&1 | grep COMET >> ../logs/gate_metrics.txt
echo GATE_DONE
