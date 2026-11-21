#!/bin/bash
# matched-latency / matched-flicker comparison against SSBD
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
run() { G=$1; O=$2; shift 2; [ -s ../stream/test500_$O.jsonl ] && [ $(wc -l < ../stream/test500_$O.jsonl) -ge 500 ] || CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/test.jsonl "$@" --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; }
# (b) SSBD with larger display masks: quality/NE/RAL only (light, on GPU2 next to the NAT baseline)
( run 2 nllboff_ssbd_m8 --encdec ../ckpt/nllb_off --policy ssbd --mask 8 ) &
( run 2 nllboff_ssbd_m12 --encdec ../ckpt/nllb_off --policy ssbd --mask 12 ) &
# (a) ours at larger k on GPU0+1 (Dream-7B needs 2 GPUs), after the retrans timing job on GPU0 finishes
until grep -q TIMING_DONE ../logs/chain_timing.out; do sleep 30; done
for K in 10 8 12; do run 0,1 nllbwk_k${K}_dream3_th0.4 --encdec ../ckpt/nllb_waitk --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4; done
for K in 10 12; do run 0 nllbwk_k${K}_none --encdec ../ckpt/nllb_waitk --k $K; done
wait
$PY stream_metrics.py ../stream/test500_nllboff_ssbd_m*.jsonl ../stream/test500_nllbwk_k*_dream3_th0.4.jsonl ../stream/test500_nllbwk_k*_none.jsonl | cut -c1-140
echo VS_DONE
