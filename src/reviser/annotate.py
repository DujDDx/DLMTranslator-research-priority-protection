#!/usr/bin/env python3
"""Minimal-edit revision labels from a large LLM (proposal §3.4).

For each sample (src_prefix, committed, draft) the annotator rewrites the draft
window ONLY where it is wrong given the source received so far; acceptable text
is copied unchanged. The result is stored as `clean_target` (and `changed`).

Chunked + resumable: input is processed in chunks of --chunk samples, each chunk
written to <outdir>/chunkNNNN.jsonl when done; finished chunks are skipped.

  python annotate.py --inp data/wmt18_all/test.jsonl --outdir labels/wmt18_test \
      --model ../models/Qwen3-14B
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are an expert Chinese-to-English translator who revises live subtitles."

USER = """Chinese source received so far (it may stop in the middle of a sentence):
{src}

English subtitle already shown and finalized (cannot be changed):
{committed}

English subtitle draft that continues the finalized part (editable):
{draft}

Correct the draft ONLY where it is wrong given the Chinese received so far:
- fix mistranslations, wrong words, names, numbers or meaning, and grammar errors;
- fix parts that the newly received Chinese shows to be wrong;
- delete content that the Chinese received so far does not support (guesses);
- do NOT rephrase, restyle or "improve" text that is already acceptable.
IMPORTANT: the draft is allowed to lag behind the Chinese. NEVER add words after the
draft's last word to translate Chinese the draft has not reached yet; another system
continues the translation later. Only change or delete what is already in the draft
(you may insert a missing word inside it).
If the draft is acceptable, copy it exactly.
Output only the corrected draft on one line, nothing else.

Examples:
Chinese: 俄罗斯是目前定义比特币为非法的最大国
Draft: Russia is currently the country defining Bitcoin as illegal
Output: Russia is currently the largest country defining Bitcoin as illegal

Chinese: 但现在该公司使用
Draft: But this company
Output: But this company

Chinese: 北京最近宣布计划斥资138亿元人民币修建
Draft: Beijing recently announced plans to spend 13.8 billion yuan (US$2 billion) on building
Output: Beijing recently announced plans to spend 13.8 billion yuan on building"""


def strip_tail_extension(draft, out):
    """Remove words the annotator appended after the draft's end (drafter's job)."""
    import difflib
    d, o = draft.split(), out.split()
    ops = difflib.SequenceMatcher(a=d, b=o, autojunk=False).get_opcodes()
    if ops and ops[-1][0] == "insert" and ops[-1][1] == len(d):
        o = o[: ops[-1][3]]
    return " ".join(o)


def build(tok, x):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(src=x["src_prefix"],
                                                    committed=x["committed"] or "(nothing yet)",
                                                    draft=x["draft"])}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def clean(out):
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    out = out.split("\n")[0].strip()
    out = re.sub(r"^(corrected draft|draft)\s*:\s*", "", out, flags=re.I)
    if len(out) > 1 and out[0] == out[-1] and out[0] in "\"'“”":
        out = out[1:-1]
    return " ".join(out.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-mem", default="14GiB", help="per-GPU memory cap for weights")
    ap.add_argument("--temp", type=float, default=0.0, help=">0: sample (label-consistency check)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    if a.limit:
        data = data[: a.limit]
    os.makedirs(a.outdir, exist_ok=True)
    chunks = [(i, data[s: s + a.chunk]) for i, s in enumerate(range(0, len(data), a.chunk))]
    todo = [(i, c) for i, c in chunks if not os.path.exists(os.path.join(a.outdir, f"chunk{i:04d}.jsonl"))]
    print(f"{len(data)} samples, {len(chunks)} chunks, {len(todo)} to do", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    n_gpu = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float16, device_map="auto",
        max_memory={i: a.max_mem for i in range(n_gpu)}).eval()

    for ci, chunk in todo:
        t0 = time.time()
        order = sorted(range(len(chunk)), key=lambda j: len(chunk[j]["src_prefix"]) + len(chunk[j]["committed"]))
        outs = [None] * len(chunk)
        for b in range(0, len(order), a.bs):
            idx = order[b: b + a.bs]
            prompts = [build(tok, chunk[j]) for j in idx]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            dlen = max(len(tok(" " + chunk[j]["draft"]).input_ids) for j in idx)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=dlen + 24, do_sample=a.temp > 0,
                                     temperature=a.temp or None, top_p=0.95 if a.temp else None, top_k=None,
                                     pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for j, t in zip(idx, texts):
                raw = clean(t)
                outs[j] = (strip_tail_extension(chunk[j]["draft"], raw), raw)
        path = os.path.join(a.outdir, f"chunk{ci:04d}.jsonl")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for x, (o, raw) in zip(chunk, outs):
                f.write(json.dumps({**x, "clean_target": o, "raw_label": raw,
                                    "changed": o != " ".join(x["draft"].split())},
                                   ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        print(f"chunk {ci} done: {len(chunk)} samples in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
