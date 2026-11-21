#!/usr/bin/env python3
"""Offline (full-sentence) BLEU of a drafter adapter on dev100, using its own prompt style."""
import json, sys, os, torch, sacrebleu
sys.path.insert(0, os.path.dirname(__file__))
from train_drafter import drafter_prompt, load_style
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
adapter = sys.argv[1]; data = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "data/dev100.jsonl")
rows = [json.loads(l) for l in open(data)]
base = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "left"
m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16).cuda(), adapter).eval()
style = load_style(adapter); hyp = []
for i in range(0, len(rows), 25):
    enc = tok([drafter_prompt(r["zh"], True, "", style) for r in rows[i:i+25]], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
    hyp += [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0] for x in g]
print(f"{adapter} style={style} offline BLEU {sacrebleu.corpus_bleu(hyp, [[r['en'] for r in rows]]).score:.2f}")
