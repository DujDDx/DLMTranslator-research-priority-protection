#!/usr/bin/env python3
"""LoRA prefix-to-prefix fine-tuning of the drafter (wait-k style).

Prompt  = drafter_prompt(src, complete, prefix, style)  (no loss)
Target  = seg_text(segment) (+ eos if complete)        (loss)
--style chat uses the Qwen chat template (keeps the instruct model's translation ability).
Resumable: adapter + optimizer state saved every --save-every steps.
"""
import argparse
import json
import math
import os
import random

import torch
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


SYS = "Translate the Chinese into English. The Chinese may be an unfinished prefix (marked with …); translate only what is given."


def drafter_prompt(src, complete, prefix="", style="plain"):
    """Full prompt incl. the already shown target words (prefix). The next target text
    starts with a space iff prefix is non-empty (see seg_text)."""
    tail = "" if complete else " …"
    if style == "chat":  # Qwen2.5 chat template, written out so the prefix can follow the assistant tag
        p = (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{src}{tail}<|im_end|>\n"
             f"<|im_start|>assistant\n")
        return p + prefix
    p = f"Translate the Chinese into English.\nChinese: {src}{tail}\nEnglish:"
    return p + (" " + prefix if prefix else "")


def seg_text(segment, prefix, style="plain"):
    return segment if (style == "chat" and not prefix) else " " + segment


def load_style(adapter_dir):
    f = os.path.join(adapter_dir, "prompt_style.txt")
    return open(f).read().strip() if os.path.exists(f) else "plain"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", choices=["plain", "chat"], default="chat")
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda()
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    adir = os.path.join(a.out, "adapter_last")
    if os.path.exists(adir):
        model = PeftModel.from_pretrained(base, adir, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]

    def collate(batch):
        ids, labs = [], []
        for x in batch:
            p = tok(drafter_prompt(x["src"], x["complete"], x["prefix"], a.style)).input_ids
            t = tok(seg_text(x["segment"], x["prefix"], a.style)).input_ids if x["segment"] else []
            if x["complete"]:
                t = t + [tok.eos_token_id]
            if not t:
                continue
            ids.append(p + t); labs.append([-100] * len(p) + t)
        n = max(map(len, ids))
        att = [[1] * len(s) + [0] * (n - len(s)) for s in ids]
        ids = [s + [tok.pad_token_id] * (n - len(s)) for s in ids]
        labs = [s + [-100] * (n - len(s)) for s in labs]
        return torch.tensor(ids), torch.tensor(att), torch.tensor(labs)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_batches = math.ceil(len(data) / a.bs)
    total = a.epochs * n_batches
    sch = get_cosine_schedule_with_warmup(opt, int(0.03 * total), total)
    scaler = torch.cuda.amp.GradScaler()
    step = 0
    st_path = os.path.join(a.out, "optim_last.pt")
    if os.path.exists(st_path):
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"])
        step = st["step"]
        print(f"[resume] from step {step}", flush=True)
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.Random(a.seed + ep).shuffle(order)
        for i in range(n_batches):
            if ep * n_batches + i < step:
                continue
            ids, att, lab = collate([data[j] for j in order[i * a.bs:(i + 1) * a.bs]])
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
            scaler.scale(out.loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{total} loss {out.loss.item():.4f}", flush=True)
            if step % a.save_every == 0:
                model.save_pretrained(adir)
                open(os.path.join(adir, "prompt_style.txt"), "w").write(a.style)
                torch.save({"opt": opt.state_dict(), "sch": sch.state_dict(),
                            "scaler": scaler.state_dict(), "step": step}, st_path + ".tmp")
                os.replace(st_path + ".tmp", st_path)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    tok.save_pretrained(os.path.join(a.out, "adapter"))
    open(os.path.join(a.out, "adapter", "prompt_style.txt"), "w").write(a.style)
    print("done", flush=True)


if __name__ == "__main__":
    main()
