#!/bin/bash
# RAM-gated sharded baselines: <=15 procs, staggered, launch only if >=12GB host RAM available
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
M=../ckpt/nllb_off
MAXP=15
declare -a Q
add() { O=$1; N=$2; shift 2; for i in $(seq 0 $((N-1))); do Q+=("$O|$i/$N|$*"); done; }
add nllboff_retrans_m0 5 --encdec $M --policy retrans --mask 0
add nllboff_retrans_m3 5 --encdec $M --policy retrans --mask 3
add nllboff_ssbd_m3 4 --encdec $M --policy ssbd --mask 3 --beta 0.2
add nllboff_ssbd_m5 4 --encdec $M --policy ssbd --mask 5 --beta 0.2
add nllboff_k1000_none 1 --encdec $M --k 1000
add nllbbase_k1000_none 1 --encdec ../models/nllb-200-distilled-600M --k 1000
declare -a PIDS
for item in "${Q[@]}"; do
  IFS='|' read -r O SH ARGS <<< "$item"; i=${SH%/*}; F=../stream/test500_$O.jsonl; OUT=${F%.jsonl}.sh$i.jsonl
  [ "$O|$SH" = "nllboff_ssbd_m3|0/4" ] && continue   # already running separately
  while true; do
    run=$(ps -u $USER -o args= | grep -c "[s]tream.py")
    av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$run" -lt "$MAXP" ] && [ "$av" -ge 12 ] && break; sleep 15; done
  G=$(for g in 0 1 2; do echo "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g | wc -l) $g"; done | sort -n | head -1 | cut -d' ' -f2)
  CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl $ARGS --shard $SH --skip $F --out $OUT > ../logs/par_${O}_$i.log 2>&1 &
  echo "launch $O $SH gpu$G avail ${av}G"; sleep 25
done
wait
for O in nllboff_retrans_m0 nllboff_retrans_m3 nllboff_ssbd_m3 nllboff_ssbd_m5 nllboff_k1000_none nllbbase_k1000_none; do
  F=../stream/test500_$O.jsonl; $PY merge_shards.py $F $F ${F%.jsonl}.sh*.jsonl && mkdir -p ../stream/shards && mv ${F%.jsonl}.sh*.jsonl ../stream/shards/; done
$PY stream_metrics.py ../stream/test500_nllboff_*.jsonl ../stream/test500_nllbbase_k1000_none.jsonl ../stream/test500_nllbwk_k?_none.jsonl ../stream/test500_nllbwk_k?_dream3_th0.4.jsonl ../stream/test500_nllbwk_k4_sdar4_th0.4.jsonl | cut -c1-140
echo PAR_DONE
