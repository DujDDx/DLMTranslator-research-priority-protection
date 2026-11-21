#!/bin/bash
# Job queue: slotdd0.95 + CJK ban at different k (latency curve), dev200. Each GPU joins when its current work ends.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python; cd /mnt/hdd2/workspace/translate/drafter
Q=../logs/q_lat
JOBS=("4" "2" "3" "6")
worker() { local G=$1
  for K in "${JOBS[@]}"; do
    mkdir $Q/k$K 2>/dev/null || continue
    F=dev200_nllbwk_k${K}_v2sdar4_Afixw_th0.7_fr_slotdd0.95cjk
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixw/final --th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk --out ../stream/$F.jsonl > ../logs/$F.log 2>&1
  done; }
full() { [ -f $1 ] && [ $(wc -l < $1) -ge $2 ]; }
( until full ../stream/test500_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_slotdd0.95.jsonl 500; do sleep 60; done; worker 0 ) &
( until grep -q NEXT_DONE ../logs/chain_next.out; do sleep 60; done; worker 1 ) &
( until full ../stream/x1k_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_slotdd0.95.jsonl 1000; do sleep 60; done; worker 2 ) &
wait
$PY stream_metrics.py ../stream/dev200_*slotdd0.95cjk.jsonl > ../logs/lat_metrics.txt 2>&1
$PY ../analysis/artifacts.py ../stream/dev200_*slotdd0.95cjk.jsonl >> ../logs/lat_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py ../stream/dev200_*slotdd0.95cjk.jsonl 2>&1 | grep COMET >> ../logs/lat_metrics.txt
echo LAT_DONE
