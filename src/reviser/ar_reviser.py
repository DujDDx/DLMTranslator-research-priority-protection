#!/usr/bin/env python3
"""Autoregressive reviser baseline: causal LM rewrites the draft window.

Prompt:  Source: <src prefix>\nCommitted: <committed>\nDraft: <draft>\nRevised:
Target:  " <target>" + eos         (loss on target tokens only)

  train:   python ar_reviser.py train --data reviser/data/wmt18 --model Qwen/Qwen2.5-0.5B-Instruct --out ckpt/ar
  predict: python ar_reviser.py predict --ckpt ckpt/ar --inp reviser/data/wmt18/test.jsonl --out preds/ar.jsonl
"""
import argparse
import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def prompt(x):
    return (f"Source: {x['src_prefix']}\nCommitted: {x['committed']}\n"
            f"Draft: {x['draft']}\nRevised:")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def train(a):
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    data = load(os.path.join(a.data, "train.jsonl"))

    def collate(batch):
        ids, labels = [], []
        for x in batch:
            p = tok(prompt(x)).input_ids[-a.max_prompt:]
            t = tok(" " + x["target"]).input_ids + [tok.eos_token_id]
            ids.append(p + t)
            labels.append([-100] * len(p) + t)
        n = max(map(len, ids))
        pad = tok.pad_token_id or tok.eos_token_id
        att = [[1] * len(s) + [0] * (n - len(s)) for s in ids]
        ids = [s + [pad] * (n - len(s)) for s in ids]
        labels = [s + [-100] * (n - len(s)) for s in labels]
        return torch.tensor(ids), torch.tensor(att), torch.tensor(labels)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n_batches = math.ceil(len(data) / a.bs)
    total = a.epochs * (n_batches // a.accum)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.cuda.amp.GradScaler()
    step = 0
    ck = os.path.join(a.out, "resume.pt")
    if os.path.exists(ck):  # resume after being killed
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"]); step = st["step"]
        print(f"[resume] from step {step}", flush=True)
    model.train()
    done_batches = step * a.accum
    for ep in range(a.epochs):
        if done_batches >= (ep + 1) * n_batches:
            continue
        order = list(range(len(data)))
        random.Random(a.seed + ep).shuffle(order)  # deterministic order for resume
        start = max(0, done_batches - ep * n_batches)
        for i in range(start, n_batches):
            ids, att, lab = collate([data[j] for j in order[i * a.bs:(i + 1) * a.bs]])
            lab = lab.cuda()[:, 1:]
            sel = lab != -100
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, :-1]
                logits = model.lm_head(h[sel])  # only target positions
            loss = torch.nn.functional.cross_entropy(logits.float(), lab[sel]) / a.accum
            scaler.scale(loss).backward()
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step(); step += 1
                if step % 20 == 0:
                    print(f"ep {ep} step {step}/{total} loss {loss.item() * a.accum:.4f}", flush=True)
                if step % a.save_every == 0:
                    os.makedirs(a.out, exist_ok=True)
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                                "scaler": scaler.state_dict(), "step": step}, ck + ".tmp")
                    os.replace(ck + ".tmp", ck)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    if os.path.exists(ck):
        os.remove(ck)


@torch.no_grad()
def predict(a):
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, torch_dtype=torch.float16).cuda().eval()
    data = load(a.inp)
    if a.limit:
        data = data[: a.limit]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for b in range(0, len(data), a.bs):
            batch = data[b: b + a.bs]
            enc = tok([prompt(x) for x in batch], return_tensors="pt", padding=True).to("cuda")
            torch.cuda.synchronize(); t0 = time.time()
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            torch.cuda.synchronize(); dt = (time.time() - t0) / len(batch)
            gen = out[:, enc.input_ids.shape[1]:]
            for x, g in zip(batch, gen):
                n_tok = int((g != (tok.pad_token_id or tok.eos_token_id)).sum()) + 1
                pred = tok.decode(g, skip_special_tokens=True).strip().split("\n")[0]
                f.write(json.dumps({**x, "pred": " ".join(pred.split()), "nfe": n_tok, "sec": dt},
                                   ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--model", required=True)
    t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--bs", type=int, default=8); t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-5); t.add_argument("--max-prompt", type=int, default=384)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--save-every", type=int, default=200)
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True); p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True); p.add_argument("--bs", type=int, default=1)
    p.add_argument("--max-new", type=int, default=64); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
