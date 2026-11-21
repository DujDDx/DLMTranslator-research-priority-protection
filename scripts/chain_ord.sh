#!/bin/bash
# Latency mechanisms (dev200, final config Afixwrv slotdd0.95 CJK-ban th0.7 +fr):
#  dr  = draft-then-revise order (drafter words shown at once, DLM revises window incl. fresh words)
#  skX = evidence-gated DLM skip (min drafter logprob over window > X)
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_ord
DEC="--th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk"
JOBS=("k2_dr|2|--order dr" "k4_dr|4|--order dr" "k2_drnew|2|--order dr --rev-only-new" "k2_sk-3|2|--rev-skip -3" "k2_sk-5|2|--rev-skip -5" "k2_dr_sk-3|2|--order dr --rev-skip -3" "k1_dr|1|--order dr" "k2_sk-2|2|--rev-skip -2")
worker() { local G=$1
  for J in "${JOBS[@]}"; do IFS='|' read N K A <<< "$J"
    mkdir $Q/$N 2>/dev/null || continue
    F=dev200_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_$N
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final $DEC $A --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
    echo DONE_$N
  done; }
for G in 0 1 2; do ( sleep $((G*20)); worker $G ) & done
wait
L=$(ls ../stream/dev200_nllbwk_k[124]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk.jsonl ../stream/dev200_nllbwk_k[124]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_{dr,drnew,sk,k}*.jsonl 2>/dev/null | sort -u)
$PY stream_metrics.py $L > ../logs/ord_metrics.txt 2>&1
$PY ../analysis/artifacts.py $L >> ../logs/ord_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py $L 2>&1 | grep COMET >> ../logs/ord_metrics.txt
grep -h "reviser calls" ../logs/dev200_*_slotdd0.95cjk_*.log >> ../logs/ord_metrics.txt
echo ORD_DONE
