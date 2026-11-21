#!/usr/bin/env python3
"""LoRA masked-diffusion fine-tuning of a pretrained DLM (Dream-7B) as the reviser.

Input  = chat prompt (compact): source prefix, finalized text, editable draft.
Output = clean_target followed by <|endoftext|> padding, fixed length
         L = len(draft tokens) + PAD (same rule at inference, so no length prediction).
Training: mask a fraction t~U(eps,1) of output tokens, CE on masked positions (Dream's
logits are shifted AR-style: position i-1 predicts token i).
Decoding:
  mask   : output starts fully masked, confidence-based parallel unmasking (steps).
  draft  : output starts as the draft tokens (+ masks for the pad region); one pass
           predicts every position, positions whose prediction disagrees with the canvas
           and has conf >= tau are replaced; repeat up to K passes (few-step editing).

  train:   python dream_ft.py train --data data/clean_more --out ../ckpt/dream_lora
  predict: python dream_ft.py predict --ckpt ../ckpt/dream_lora/final --inp data/clean_more/test.jsonl \
               --out ../preds/dream_lora.test.jsonl --mode mask --steps 8
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE = "../models/Dream-v0-Instruct-7B"
MASK, EOT = 151666, 151643
PAD = 8
SYS = "You revise live Chinese-to-English subtitles. Fix only real errors in the draft given the Chinese received so far; copy acceptable text exactly; never translate ahead of the draft."


def prompt(tok, x):
    u = (f"Chinese so far: {x['src_prefix']}\nFinalized: {x['committed'] or '(none)'}\n"
         f"Draft: {x['draft']}\nCorrected draft:")
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": u}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def out_len(tok, draft):
    return len(tok(" " + draft, add_special_tokens=False).input_ids) + PAD


def encode(tok, x):
    p = tok(prompt(tok, x), add_special_tokens=False).input_ids
    L = out_len(tok, x["draft"])
    t = tok(x["clean_target"], add_special_tokens=False).input_ids[:L - 1]
    y = t + [EOT] * (L - len(t))
    return p, y


def load(path, lora_dir=None, max_mem="14GiB", skip0=False):
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    n = torch.cuda.device_count()
    mm = {i: ("0GiB" if (skip0 and i == 0 and n > 1) else max_mem) for i in range(n)}
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float16,
                                      device_map="auto", max_memory=mm)
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir)
        model = model.merge_and_unload()
    return tok, model


def logits_of(model, x):
    lg = model(x, "full", None).logits
    return torch.cat([lg[:, :1], lg[:, :-1]], dim=1)


def train(a):
    from peft import LoraConfig, get_peft_model
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok, model = load(BASE, max_mem=a.max_mem)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    dev = next(model.parameters()).device

    rows = [json.loads(l) for l in open(os.path.join(a.data, "train.jsonl"), encoding="utf-8")]
    random.shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    data = []
    for x in rows:
        p, y = encode(tok, x)
        if len(p) + len(y) <= a.max_len:
            data.append((p, y))
    print(f"{len(data)}/{len(rows)} samples fit", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = len(data) // (a.bs * a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 100) * max(0.05, 1 - s / max(1, steps)))
    scaler = torch.amp.GradScaler()
    os.makedirs(a.out, exist_ok=True)
    step, t0, run = 0, time.time(), 0.0
    model.train()
    for ep in range(a.epochs):
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]) + len(data[i][1]) + random.random() * 30)
        batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
        random.shuffle(batches)
        for bi, b in enumerate(batches):
            T = max(len(data[i][0]) + len(data[i][1]) for i in b)
            ids = torch.full((len(b), T), EOT, dtype=torch.long)
            lab = torch.full((len(b), T), -100, dtype=torch.long)
            att = torch.zeros((len(b), T), dtype=torch.long)
            for r, i in enumerate(b):
                p, y = data[i]
                n = len(p) + len(y)
                seq = torch.tensor(p + y)
                tm = max(a.eps, random.random())
                m = torch.rand(len(y)) < tm
                if not m.any():
                    m[random.randrange(len(y))] = True
                yy = seq[len(p):].clone()
                lab[r, len(p):n][m] = yy[m]
                yy[m] = MASK
                seq[len(p):] = yy
                ids[r, :n] = seq
                att[r, :n] = 1
            ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
            # left-aligned padding: mask padded keys via 4D bool mask
            am = (att[:, None, None, :].bool() & att[:, None, :, None].bool())
            am = am | torch.eye(T, dtype=torch.bool, device=dev)[None, None]  # no all-masked rows
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(ids, am, pos).logits
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1).float()
            sel = lab != -100
            loss = F.cross_entropy(lg[sel], lab[sel].to(lg.device))
            scaler.scale(loss / a.accum).backward()
            run += loss.item()
            if (bi + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"ep {ep} step {step}/{steps} loss {run / (20 * a.accum):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                    run = 0.0
                if step % a.save_every == 0:
                    model.save_pretrained(os.path.join(a.out, f"step{step}"))
                if a.max_steps and step >= a.max_steps:
                    break
        if a.max_steps and step >= a.max_steps:
            break
    model.save_pretrained(os.path.join(a.out, "final"))
    print("TRAIN_DONE", flush=True)


class DreamFTReviser:
    def __init__(self, lora_dir, mode="mask", steps=8, K=2, tau=0.9, skip0=True):
        self.tok, self.model = load(BASE, lora_dir, skip0=skip0)
        self.model.eval()
        self.dev = next(self.model.parameters()).device
        self.mode, self.steps, self.K, self.tau = mode, steps, K, tau

    def _decode(self, ans):
        cut = next((j for j, t in enumerate(ans) if t in (EOT, MASK, 151645)), len(ans))
        return " ".join(self.tok.decode(ans[:cut], skip_special_tokens=True).split())

    @torch.no_grad()
    def __call__(self, x):
        p = self.tok(prompt(self.tok, x), add_special_tokens=False, return_tensors="pt").input_ids.to(self.dev)
        P = p.shape[1]
        L = out_len(self.tok, x["draft"])
        if self.mode == "mask":
            y = torch.full((1, L), MASK, dtype=torch.long, device=self.dev)
        else:
            d = self.tok(" " + x["draft"], add_special_tokens=False).input_ids
            y = torch.tensor([d + [MASK] * (L - len(d))], device=self.dev)
        seq = torch.cat([p, y], 1)
        nfe = 0
        if self.mode == "mask":
            per = max(1, math.ceil(L / self.steps))
            while (seq[0, P:] == MASK).any():
                conf, pred = logits_of(self.model, seq)[0, P:].float().softmax(-1).max(-1)
                nfe += 1
                m = seq[0, P:] == MASK
                conf[~m] = -1
                idx = conf.topk(min(per, int(m.sum()))).indices
                seq[0, P + idx] = pred[idx]
                ans = seq[0, P:].tolist()
                cut = next((j for j, t in enumerate(ans) if t == EOT), None)
                if cut is not None and MASK not in ans[:cut]:
                    break
        else:
            for k in range(self.K):
                conf, pred = logits_of(self.model, seq)[0, P:].float().softmax(-1).max(-1)
                nfe += 1
                cur = seq[0, P:]
                m = cur == MASK
                ch = (pred != cur) & ((conf >= self.tau) | m)
                if not ch.any():
                    break
                cur = torch.where(ch, pred, cur)
                seq[0, P:] = cur
                if not (seq[0, P:] == MASK).any() and k > 0:
                    break
            seq[0, P:][seq[0, P:] == MASK] = EOT
        pred = self._decode(seq[0, P:].tolist())
        return (pred if pred else x["draft"]), nfe


def predict(a):
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    r = DreamFTReviser(a.ckpt, a.mode, a.steps, a.K, a.tau, skip0=False)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = len(open(a.out).readlines()) if os.path.exists(a.out) else 0
    with open(a.out, "a", encoding="utf-8") as f:
        for i, x in enumerate(data[done:], done):
            torch.cuda.synchronize(); t0 = time.time()
            pred, nfe = r(x)
            torch.cuda.synchronize()
            f.write(json.dumps({**x, "pred": pred, "nfe": nfe, "sec": time.time() - t0}, ensure_ascii=False) + "\n")
            f.flush()
            if i < 5 or i % 200 == 0:
                print(i, nfe, f"{time.time() - t0:.2f}s |", x["draft"], "=>", pred, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--lora", type=int, default=32); t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--bs", type=int, default=8); t.add_argument("--accum", type=int, default=2)
    t.add_argument("--epochs", type=int, default=1); t.add_argument("--max-len", type=int, default=256)
    t.add_argument("--eps", type=float, default=0.05); t.add_argument("--limit", type=int, default=0)
    t.add_argument("--max-steps", type=int, default=0); t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--max-mem", default="13GiB"); t.add_argument("--seed", type=int, default=0)
    p = sp.add_parser("predict")
    p.add_argument("--ckpt", required=True); p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["mask", "draft"], default="mask")
    p.add_argument("--steps", type=int, default=8); p.add_argument("--K", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.9); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
