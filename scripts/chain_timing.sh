#!/bin/bash
# clean timing pass: first 100 test sentences, ONE job per GPU at a time (for CA-RAL of the baselines)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python; M=../ckpt/nllb_off; mkdir -p ../stream/timing
run() { G=$1; O=$2; shift 2; [ -s ../stream/timing/t100_$O.jsonl ] || CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl --limit 100 "$@" --out ../stream/timing/t100_$O.jsonl > ../logs/tim_$O.log 2>&1; }
( run 0 retrans_m0 --encdec $M --policy retrans --mask 0; run 0 retrans_m3 --encdec $M --policy retrans --mask 3 ) &
( run 1 ssbd_m3 --encdec $M --policy ssbd --mask 3; run 1 ssbd_m5 --encdec $M --policy ssbd --mask 5 ) &
( run 2 la2 --encdec $M --policy la2; run 2 nllbwk_k4_none --encdec ../ckpt/nllb_waitk --k 4 ) &
wait
$PY stream_metrics.py ../stream/timing/t100_*.jsonl | cut -c1-140
echo TIMING_DONE
