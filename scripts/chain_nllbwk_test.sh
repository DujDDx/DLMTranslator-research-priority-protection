#!/bin/bash
# test500 grid for the wait-k fine-tuned NLLB-600M drafter + bootstrap vs Qwen-1.5B drafter
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=../.venv/bin/python
A="--test data/test.jsonl --encdec ../ckpt/nllb_waitk"
run() { G=$1; D=$2; O=$3; shift 3; [ -s ../stream/test500_$O.jsonl ] || DLM=$D CUDA_VISIBLE_DEVICES=$G $PY stream.py $A "$@" --out ../stream/test500_$O.jsonl > ../logs/t500_$O.log 2>&1; }
( for K in 4 2 6 8 1000; do run 0 dream nllbwk_k${K}_none --k $K; done
  run 0 fastdllm nllbwk_k4_fdl_th0.4 --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_fastdllm/final --th 0.4
  run 0 sdar4 nllbwk_k4_sdar4_th0.4 --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/edit_sdar4/final --th 0.4 ) &
( for K in 4 2 6; do run 1,2 dream nllbwk_k${K}_dream3_th0.4 --k $K --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4; done ) &
wait
$PY stream_metrics.py ../stream/test500_nllbwk_*.jsonl ../stream/test500_v4kd_k?_none.jsonl ../stream/test500_v4kd_k?_*th0.4.jsonl | cut -c1-140
echo "== bootstrap: nllbwk vs Qwen (same reviser/k)"
$PY paired_boot.py ../stream/test500_v4kd_k4_none.jsonl ../stream/test500_nllbwk_k4_none.jsonl
$PY paired_boot.py ../stream/test500_v4kd_k4_dream3_th0.4.jsonl ../stream/test500_nllbwk_k4_dream3_th0.4.jsonl
echo "== bootstrap: reviser gain on nllbwk"
$PY paired_boot.py ../stream/test500_nllbwk_k4_none.jsonl ../stream/test500_nllbwk_k4_dream3_th0.4.jsonl ../stream/test500_nllbwk_k4_sdar4_th0.4.jsonl ../stream/test500_nllbwk_k4_fdl_th0.4.jsonl ../stream/test500_nllbwk_k8_none.jsonl
for S in dev200 test500; do $PY summarize_arch.py $S > ../results/${S}_by_arch.md; done
echo NWT_DONE
