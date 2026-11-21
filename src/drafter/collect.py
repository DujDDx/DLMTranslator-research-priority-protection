#!/usr/bin/env python3
"""Batched wait-k drafter runs to collect reviser training windows.

Runs the drafter (no reviser) on many sentences in parallel, step by step, and
writes for sampled steps the window the reviser would see at that step:
  src_prefix (after the new source arrived), committed, draft (= last W words
  shown before the drafter writes at this step).
Each sentence gets a k drawn from --ks so the windows cover several latency
regimes. Output rows match the reviser data format (target = draft, i.e. still
to be labelled by annotate.py).

  python collect.py --src sents.zh --out windows.jsonl --ks 2,4,6 --per-sent 6
"""
import argparse
import json
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from train_drafter import drafter_prompt, load_style  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="one Chinese sentence per line")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="2,4,6")
    ap.add_argument("--ratio", type=float, default=0.62)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--per-sent", type=int, default=6, help="windows sampled per sentence")
    ap.add_argument("--bs", type=int, default=48, help="sentences processed together")
    ap.add_argument("--tag", default="col")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    ks = [int(k) for k in a.ks.split(",")]

    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float16).cuda()
    model = PeftModel.from_pretrained(m, a.adapter).merge_and_unload().eval()
    style = load_style(a.adapter)

    sents = [l.strip() for l in open(a.src, encoding="utf-8") if l.strip()]
    done = 0
    if os.path.exists(a.out):
        done = max([json.loads(l)["sent_idx"] for l in open(a.out, encoding="utf-8")] + [-1]) + 1
        done = (done // a.bs) * a.bs  # restart at a batch boundary
    fout = open(a.out, "a", encoding="utf-8")

    for b0 in range(done, len(sents), a.bs):
        batch = []
        for i in range(b0, min(len(sents), b0 + a.bs)):
            u = [c for c in sents[i] if not c.isspace()]
            batch.append({"i": i, "u": u, "k": rng.choice(ks), "shown": [], "fin": False, "windows": []})
        max_n = max(len(s["u"]) for s in batch)
        for g in range(a.stride, max_n + a.stride, a.stride):
            jobs = []
            for s in batch:
                n = len(s["u"])
                if s["fin"] or g - a.stride >= n:
                    continue
                gg = min(g, n)
                complete = gg == n
                src = "".join(s["u"][:gg])
                if s["shown"]:  # the window the reviser would see now
                    ws = max(0, len(s["shown"]) - a.window)
                    s["windows"].append({"src_prefix": src, "committed": " ".join(s["shown"][:ws]),
                                         "draft": " ".join(s["shown"][ws:]),
                                         "src_frac": round(gg / n, 3), "k": s["k"]})
                need = None if complete else max(0, int((gg - s["k"]) * a.ratio)) - len(s["shown"])
                if need is None or need > 0:
                    jobs.append((s, src, complete, need))
            if not jobs:
                continue
            prompts = [drafter_prompt(src, c, " ".join(s["shown"]), style)
                       for s, src, c, need in jobs]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            max_need = max(60 if need is None else need for *_, need in jobs)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=3 * max_need + 8, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            gens = out[:, enc.input_ids.shape[1]:]
            for (s, src, complete, need), gen in zip(jobs, gens):
                ended = bool((gen == tok.eos_token_id).any())
                text = tok.decode(gen, skip_special_tokens=True).split("\n")[0]
                words = text.split()
                if s["shown"] and words and text and not text[0].isspace():
                    s["shown"][-1] += words[0]; words = words[1:]
                if need is not None:
                    words = words[:need]
                s["shown"] += words
                if complete:
                    s["fin"] = True
        for s in batch:
            ws = s["windows"]
            for w in rng.sample(ws, min(a.per_sent, len(ws))):
                fout.write(json.dumps({"key": f"{a.tag}:{s['i']}", "sent_idx": s["i"], "type": "unlabeled",
                                       "step": None, **w, "target": w["draft"],
                                       "final": " ".join(s["shown"])}, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"{min(len(sents), b0 + a.bs)}/{len(sents)} sentences", flush=True)


if __name__ == "__main__":
    main()
