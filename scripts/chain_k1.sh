#!/bin/bash
# Push latency: k1 (dev200), and final-iters 2 on test500 k4 / dev200 k2. Final config otherwise.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_k1
JOBS=("dev|1|" "test|4|fit2" "dev|2|fit2" "dev|1|fit2" "test|2|fit2")
worker() { local G=$1
  for J in "${JOBS[@]}"; do IFS='|' read T K X <<< "$J"
    mkdir $Q/${T}_${K}_$X 2>/dev/null || continue
    local P=dev200; [ $T = test ] && P=test500
    local A=""; [ "$X" = fit2 ] && A="--final-iters 2"
    F=${P}_nllbwk_k${K}_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk${X:+_$X}
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/$T.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk $A --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
    echo done $F
  done; }
for G in 0 1 2; do ( sleep $((G*20)); worker $G ) & done
wait
L=$(ls ../stream/*_nllbwk_k[124]_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk*.jsonl | grep -E "dev200_nllbwk_k1|fit2")
$PY stream_metrics.py $L > ../logs/k1_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py $L 2>&1 | grep COMET >> ../logs/k1_metrics.txt
echo K1_DONE
