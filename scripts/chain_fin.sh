#!/bin/bash
# Final config Afixwrv + slotdd0.95 + CJK ban: x1k (split in halves across GPUs), test500 k2/k6.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_fin
JOBS=("x1k_a 4" "x1k_b 4" "x1k_a 3" "x1k_b 3" "test 2" "test 6" "x1k_a 2" "x1k_b 2")
worker() { local G=$1
  for J in "${JOBS[@]}"; do set -- $J; local T=$1 K=$2
    mkdir $Q/${T}_k$K 2>/dev/null || continue
    local P=$T; [ $T = test ] && P=test500
    F=${P}_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
    echo "done $F" 
  done; }
for G in 0 1 2; do ( sleep $((G*20)); worker $G ) & done
wait
echo FIN_DONE
