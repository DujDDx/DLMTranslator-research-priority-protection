#!/bin/bash
# after KD data + GPU0 diagnostics: train drafter v4 on teacher targets (GPU0), evaluate;
# meanwhile GPUs 1,2 annotate the train12 re-translation windows (extra reviser data)
cd /mnt/hdd2/workspace/translate
until grep -q KD_CHAIN_DONE logs/chain_kd2.log; do sleep 60; done
(cd reviser && NO_WAIT=1 ./run_when_idle.sh 1,2 3 -- ../.venv/bin/python annotate.py --inp data/train12_all/train.jsonl \
   --outdir ../labels/train12_all_8b/train --model ../models/Qwen3-8B --chunk 1000 --bs 12 --max-mem 9GiB) > logs/annotate_train12.log 2>&1 &
until grep -q DIAG_DONE logs/diag_gpu0.log; do sleep 60; done
NO_WAIT=1 reviser/run_when_idle.sh 0 3 -- .venv/bin/python drafter/train_drafter.py --data drafter/data/train_kd.jsonl \
   --out ckpt/drafter_lora_v4kd --style chat > logs/train_drafter_v4kd.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python drafter/offline_bleu.py ckpt/drafter_lora_v4kd/adapter
CUDA_VISIBLE_DEVICES=0 drafter/sweep.sh ../ckpt/drafter_lora_v4kd/adapter v4kd
wait
echo V4_CHAIN_DONE
