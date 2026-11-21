#!/bin/bash
# x1k (halves a/b on GPU0/1): draft-then-revise k2 for the pooled main table; GPU2: MetricX for test500 dr runs.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
DEC="--th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk --order dr"
F=nllbwk_k2_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_dr
for H in a b; do G=$([ $H = a ] && echo 0 || echo 1)
  ( DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/x1k_$H.jsonl --encdec ../ckpt/nllb_waitk --k 2 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final $DEC --out ../stream/x1k_${H}_$F.jsonl > ../logs/x1k_${H}_$F.log 2>&1 ) &
  sleep 20; done
( PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python metricx_score.py ../stream/test500_nllbwk_k[234]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_dr.jsonl > ../logs/drx_metricx.txt 2>&1 ) &
wait
cat ../stream/x1k_a_$F.jsonl ../stream/x1k_b_$F.jsonl > ../stream/x1k_$F.jsonl
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py ../stream/x1k_$F.jsonl 2>&1 | grep COMET > ../logs/drx_metrics.txt
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python metricx_score.py ../stream/x1k_$F.jsonl 2>&1 | grep MetricX >> ../logs/drx_metrics.txt
grep MetricX ../logs/drx_metricx.txt >> ../logs/drx_metrics.txt
echo DRX_DONE
