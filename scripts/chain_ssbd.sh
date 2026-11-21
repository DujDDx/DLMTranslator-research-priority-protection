#!/bin/bash
# SSBD (beta 0.2, display mask 3/5 tokens) on test500, queued behind the re-translation runs so each GPU runs one job (timing stays clean)
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
full() { [ -s ../stream/test500_$1.jsonl ] && [ $(wc -l < ../stream/test500_$1.jsonl) -ge 500 ]; }
run() { G=$1; O=$2; shift 2; [ -s ../stream/test500_$O.jsonl ] || CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl "$@" --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; }
M=../ckpt/nllb_off
( until full nllboff_retrans_m0; do sleep 60; done; run 0 nllboff_ssbd_m3 --encdec $M --policy ssbd --mask 3 --beta 0.2 ) &
( until full nllboff_retrans_m3; do sleep 60; done; run 1 nllboff_ssbd_m5 --encdec $M --policy ssbd --mask 5 --beta 0.2 ) &
wait
echo SSBD_DONE
