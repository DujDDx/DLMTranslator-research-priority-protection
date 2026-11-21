#!/bin/bash
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
until [ "$(grep -c MetricX ../logs/drx_metricx.txt 2>/dev/null)" -ge 3 ]; do sleep 60; done
for K in 1; do F=test500_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk
  for O in "" "_dr"; do A=""; [ "$O" = "_dr" ] && A="--order dr"
    DLM=sdar4 CUDA_VISIBLE_DEVICES=2 $PY stream.py --test data/test.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk $A --out ../stream/$F$O.jsonl > ../logs/$F$O.log 2>&1
  done; done
L=$(ls ../stream/test500_nllbwk_k1_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk*.jsonl)
$PY stream_metrics.py $L > ../logs/k1dr_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python comet_score.py $L 2>&1 | grep COMET >> ../logs/k1dr_metrics.txt
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=2 ../.venv_comet/bin/python metricx_score.py $L 2>&1 | grep MetricX >> ../logs/k1dr_metrics.txt
echo K1DR_DONE
