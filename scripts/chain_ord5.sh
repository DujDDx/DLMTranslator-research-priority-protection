#!/bin/bash
# test500: draft-then-revise order at k2/k3/k4 (final config) to place it on the latency/quality curve.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
DEC="--th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk --order dr"
run() { local G=$1 K=$2; F=test500_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_dr
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final $DEC --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; echo DONE_$F; }
run 0 2 & sleep 20; run 1 4 & sleep 20; run 2 3 &
wait
L=$(ls ../stream/test500_nllbwk_k[234]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk.jsonl ../stream/test500_nllbwk_k[234]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_dr.jsonl)
$PY stream_metrics.py $L > ../logs/ord5_metrics.txt 2>&1; $PY ../analysis/artifacts.py $L >> ../logs/ord5_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py $L 2>&1 | grep COMET >> ../logs/ord5_metrics.txt
echo ORD5_DONE
