#!/bin/bash
# test500 baselines with an offline NLLB-600M fine-tuned on the same KD data (full sentences): re-translation, mask-k, LA-2
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
until grep -q TRAIN_DONE ../logs/train_nllb_off.log; do sleep 30; done
run() { G=$1; O=$2; shift 2; [ -s ../stream/test500_$O.jsonl ] || CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl "$@" --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; }
M=../ckpt/nllb_off
( run 0 nllboff_retrans_m0 --encdec $M --policy retrans --mask 0 ) &
( run 1 nllboff_retrans_m3 --encdec $M --policy retrans --mask 3 ) &
( run 2 nllboff_la2 --encdec $M --policy la2; run 2 nllboff_k1000_none --encdec $M --k 1000; run 2 nllbbase_k1000_none --encdec ../models/nllb-200-distilled-600M --k 1000 ) &
wait
$PY stream_metrics.py ../stream/test500_nllboff_*.jsonl ../stream/test500_nllbbase_k1000_none.jsonl ../stream/test500_nllbwk_k?_none.jsonl ../stream/test500_nllbwk_k?_dream3_th0.4.jsonl ../stream/test500_nllbwk_k4_sdar4_th0.4.jsonl | cut -c1-140
echo BASE_DONE
