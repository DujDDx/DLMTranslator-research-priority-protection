#!/bin/bash
# After the decoding sweep: (GPU1) slot-prefix-reveal fine-tune of Afixw; (GPU0/2) drafter-verified gate sweep.
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
until grep -q DEC_DONE /mnt/hdd2/workspace/translate/logs/chain_dec.out; do sleep 30; done
ev() { local G=$1 CKN=$2 N=$3; shift 3; local F=dev200_nllbwk_k4_v2sdar4_${CKN}_th0.7_fr_$N
  cd $D; [ -f ../stream/$F.jsonl ] && [ $(wc -l < ../stream/$F.jsonl) -ge 200 ] && return
  DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_$CKN/final --th 0.7 --final-rev "$@" --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; }
( N=Afixwrv; O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N
  cd $R; [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=1 $PY dream_edit2.py train --data data/v2full --init ../ckpt/v2_sdar4_Afixw/final \
      --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.3 --p-reveal 0.5 --limit 24000 --lr 3e-5 --lr-new 3e-4 > ../logs/train_v2_sdar4_$N.log 2>&1
  ev 1 Afixwrv slotdd0.9 --rev-dec slotdd --rev-tau 0.9
  ev 1 Afixwrv slot0.9 --rev-dec slot --rev-tau 0.9
  ev 1 Afixwrv topk ) &
( ev 0 Afixw topk_g0.5 --rev-gate 0.5; ev 0 Afixw slotdd0.9_g0.5 --rev-dec slotdd --rev-tau 0.9 --rev-gate 0.5; ev 0 Afixw topk_gmin2 --rev-gate 2.0 --rev-gate-mode min ) &
( ev 2 Afixw topk_g0.2 --rev-gate 0.2; ev 2 Afixw slotdd0.9_g0.2 --rev-dec slotdd --rev-tau 0.9 --rev-gate 0.2; ev 2 Afixw topk_g1.0 --rev-gate 1.0 ) &
wait
cd $D; $PY stream_metrics.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw*_th0.7_fr*.jsonl > ../logs/next_metrics.txt 2>&1
$PY ../analysis/artifacts.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw*_th0.7_fr*.jsonl >> ../logs/next_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py ../stream/dev200_nllbwk_k4_v2sdar4_Afixw*_th0.7_fr*.jsonl >> ../logs/next_metrics.txt 2>&1
echo NEXT_DONE
