#!/bin/bash
# Final-pass knobs (dev200, Afixwrv k4 slotdd0.95 CJK-ban th0.7 +fr): own threshold / window / iterations.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_fp
JOBS=("fth0.5|--final-th 0.5" "fth0.6|--final-th 0.6" "fw40|--final-window 40" "fit2|--final-iters 2" "fth0.5fw40fit2|--final-th 0.5 --final-window 40 --final-iters 2" "fth0.4|--final-th 0.4")
worker() { local G=$1
  for J in "${JOBS[@]}"; do local N=${J%%|*} A=${J#*|}
    mkdir $Q/$N 2>/dev/null || continue
    F=dev200_nllbwk_k4_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk_$N
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixwrv/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk $A --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
  done; }
for G in 0 1 2; do ( sleep $((G*20)); worker $G ) & done
wait
$PY stream_metrics.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk*.jsonl > ../logs/fp_metrics.txt 2>&1
$PY ../analysis/artifacts.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk*.jsonl >> ../logs/fp_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk*.jsonl 2>&1 | grep COMET >> ../logs/fp_metrics.txt
echo FP_DONE
