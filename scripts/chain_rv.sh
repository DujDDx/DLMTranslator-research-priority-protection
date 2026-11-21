#!/bin/bash
# Queue for Afixwrv (slot-prefix-reveal fine-tuned) + slotdd0.95 + CJK ban; a GPU joins once it is idle.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_rv
JOBS=("test 4 test500" "dev 4 dev200" "dev 3 dev200" "dev 2 dev200" "test 3 test500")
idle() { [ $(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]; }
worker() { local G=$1
  for J in "${JOBS[@]}"; do set -- $J; local T=$1 K=$2 P=$3
    mkdir $Q/${P}_k$K 2>/dev/null || continue
    until idle $G; do sleep 60; done
    F=${P}_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
  done; }
for G in 0 1 2; do ( sleep $((G*20)); worker $G ) & done
wait
echo RV_DONE
