#!/bin/bash
# sharded baselines on all 3 GPUs (quality only; timing measured separately later)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
M=../ckpt/nllb_off
gi=0
job() { O=$1; N=$2; shift 2; F=../stream/test500_$O.jsonl
  for i in $(seq 0 $((N-1))); do G=$((gi % 3)); gi=$((gi+1))
    CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl "$@" --shard $i/$N --skip $F --out ${F%.jsonl}.sh$i.jsonl > ../logs/par_${O}_$i.log 2>&1 &
  done; }
job nllboff_retrans_m0 6 --encdec $M --policy retrans --mask 0
job nllboff_retrans_m3 6 --encdec $M --policy retrans --mask 3
job nllboff_ssbd_m3 4 --encdec $M --policy ssbd --mask 3 --beta 0.2
job nllboff_ssbd_m5 4 --encdec $M --policy ssbd --mask 5 --beta 0.2
job nllboff_k1000_none 1 --encdec $M --k 1000
job nllbbase_k1000_none 1 --encdec ../models/nllb-200-distilled-600M --k 1000
wait
for O in nllboff_retrans_m0 nllboff_retrans_m3 nllboff_ssbd_m3 nllboff_ssbd_m5 nllboff_k1000_none nllbbase_k1000_none; do
  F=../stream/test500_$O.jsonl; $PY merge_shards.py $F $F ${F%.jsonl}.sh*.jsonl; done
$PY stream_metrics.py ../stream/test500_nllboff_*.jsonl ../stream/test500_nllbbase_k1000_none.jsonl ../stream/test500_nllbwk_k?_none.jsonl ../stream/test500_nllbwk_k?_dream3_th0.4.jsonl ../stream/test500_nllbwk_k4_sdar4_th0.4.jsonl | cut -c1-140
echo PAR_DONE
