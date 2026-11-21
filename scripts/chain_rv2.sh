#!/bin/bash
# GPU0/1: full-epoch slot-prefix-reveal fine-tunes from Afixw (p_reveal 0.5 / 0.8), then dev200 eval (final decoding).
# GPU2: test500 ablations to isolate components (Afixw slot0.95 w/o dedup; Afixw slotdd0.95 + CJK ban).
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/hdd2/workspace/translate/.venv/bin/python
R=/mnt/hdd2/workspace/translate/reviser; D=/mnt/hdd2/workspace/translate/drafter
DEC="--th 0.7 --final-rev --rev-dec slotdd --rev-tau 0.95 --rev-nocjk"
tr() { local G=$1 N=$2 PR=$3
  local O=/mnt/hdd5/workspace/translate/ckpt/v2_sdar4_$N; mkdir -p $O; ln -sfn $O $R/../ckpt/v2_sdar4_$N
  cd $R; [ -f $O/final/v2.pt ] || DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY dream_edit2.py train --data data/v2full --init ../ckpt/v2_sdar4_Afixw/final \
      --out $O --use ev,cov,fpw --max-mem 14GiB --nodrop --w-null 0.3 --p-reveal $PR --lr 5e-5 --lr-new 5e-4 > ../logs/train_v2_sdar4_$N.log 2>&1
  [ -f $O/final/v2.pt ] || { echo TRAIN_FAIL_$N; return; }
  cd $D; for K in 4 2; do F=dev200_nllbwk_k${K}_v2sdar4_${N}_th0.7_fr_slotdd0.95cjk
    DLM=sdar4 CUDA_VISIBLE_DEVICES=$G $PY stream.py --test data/dev.jsonl --encdec ../ckpt/nllb_waitk --k $K --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_$N/final $DEC --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; done
  echo DONE_$N; }
ab() { local N=$1; shift; cd $D; F=test500_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_$N
  DLM=sdar4 CUDA_VISIBLE_DEVICES=2 $PY stream.py --test data/test.jsonl --encdec ../ckpt/nllb_waitk --k 4 --reviser v2 --reviser-ckpt ../ckpt/v2_sdar4_Afixw/final --th 0.7 --final-rev "$@" --out ../stream/$F.jsonl > ../logs/$F.log 2>&1; echo DONE_$F; }
tr 0 Afixwrv5e 0.5 &
tr 1 Afixwrv8e 0.8 &
( ab slot0.95 --rev-dec slot --rev-tau 0.95; ab slotdd0.95cjk --rev-dec slotdd --rev-tau 0.95 --rev-nocjk ) &
wait
cd $D; L=$(ls ../stream/dev200_*Afixwrv[58]e*.jsonl ../stream/test500_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_slot0.95.jsonl ../stream/test500_nllbwk_k4_v2sdar4_Afixw_th0.7_fr_slotdd0.95cjk.jsonl 2>/dev/null)
$PY stream_metrics.py $L > ../logs/rv2_metrics.txt 2>&1; $PY ../analysis/artifacts.py $L >> ../logs/rv2_metrics.txt 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv_comet/bin/python comet_score.py $L 2>&1 | grep COMET >> ../logs/rv2_metrics.txt
echo RV2_DONE
