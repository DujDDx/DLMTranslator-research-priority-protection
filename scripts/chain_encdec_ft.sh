#!/bin/bash
# wait-k fine-tune opus-mt (GPU1) and NLLB-600M (GPU2) on the KD prefix data, then evaluate on dev200
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
cd /mnt/hdd2/workspace/translate/drafter
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
H=/mnt/hdd5/workspace/translate/ckpt
for N in opus_waitk nllb_waitk; do mkdir -p $H/$N; ln -sfn $H/$N ../ckpt/$N; done
( [ -f ../ckpt/opus_waitk/model.safetensors ] || CUDA_VISIBLE_DEVICES=1 $PY train_encdec.py --model ../models/opus-mt-zh-en --out ../ckpt/opus_waitk --bs 32 --lr 5e-5 > ../logs/train_opus_waitk.log 2>&1 ) &
( [ -f ../ckpt/nllb_waitk/model.safetensors ] || CUDA_VISIBLE_DEVICES=2 $PY train_encdec.py --model ../models/nllb-200-distilled-600M --out ../ckpt/nllb_waitk --bs 16 --lr 3e-5 > ../logs/train_nllb_waitk.log 2>&1 ) &
wait
run() { G=$1; O=$2; shift 2; [ -s ../stream/dev200_$O.jsonl ] || CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl "$@" --out ../stream/dev200_$O.jsonl > ../logs/eft_$O.log 2>&1; }
for N in opus nllb; do
  for K in 2 4 6 8 1000; do run 1 ${N}wk_k${K}_none --encdec ../ckpt/${N}_waitk --k $K; done
  run 1,2 ${N}wk_k4_dream3_th0.4 --encdec ../ckpt/${N}_waitk --k 4 --reviser dreamedit --reviser-ckpt ../ckpt/dream_edit3/final --th 0.4
done
$PY stream_metrics.py ../stream/dev200_{opus,nllb}_k4_none.jsonl ../stream/dev200_{opus,nllb}wk_k*_*.jsonl ../stream/dev200_v4kd_k4_none.jsonl ../stream/dev200_v4kd_k4_dream_edit3_th0.4.jsonl
echo EFT_DONE
