#!/usr/bin/env python3
"""Masked-diffusion reviser (fine-tunes Qwen3-0.6B-diffusion-mdlm).

Layout:   [prompt tokens (same text as the AR baseline)] [canvas of N slots]
Canvas target: target tokens + <|im_end|> + <|endoftext|> padding  (N = len(draft)+slack)
so the window can grow/shrink by up to `slack` tokens (variable length via end/pad slots).

Training mixes two corruptions of the canvas (loss on the canvas only):
  mdlm   target canvas, each slot masked with prob t ~ U(0,1); loss on masked slots
  draft  draft canvas (draft + <|im_end|> + pad, i.e. the real erroneous input), extra
         masking with prob t ~ U(0, 0.5); loss on ALL slots -> learns to copy or fix

Inference modes:
  draftinit  start from the draft canvas; pass 1 predicts every slot (if the argmax
             equals the draft everywhere -> stop, i.e. the gate costs 1 pass); then
             Mask-Predict style: remask the lowest-confidence slots (linearly fewer
             each pass) and re-predict, for at most K passes
  scratch    start from an all-mask canvas, unmask the most confident N/K slots per
             pass (standard low-confidence MDLM decoding), K passes
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import Qwen2TokenizerFast as AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(__file__))
from a2d_qwen3 import A2DQwen3LMHeadModel  # noqa: E402
from ar_reviser import prompt, load  # noqa: E402


class Codec:
    def __init__(self, tok, slack, max_prompt):
        self.tok, self.slack, self.max_prompt = tok, slack, max_prompt
        self.mask = tok.mask_token_id
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.convert_tokens_to_ids("<|endoftext|>")

    def prompt_ids(self, x):
        return self.tok(prompt(x)).input_ids[-self.max_prompt:]

    def canvas(self, text, n):
        ids = self.tok(" " + text).input_ids[: n - 1] + [self.end]
        return ids + [self.pad] * (n - len(ids))

    def size(self, x):
        return len(self.tok(" " + x["draft"]).input_ids) + self.slack

    def decode(self, ids):
        ids = list(ids)
        if self.end in ids:
            ids = ids[: ids.index(self.end)]
        ids = [i for i in ids if i not in (self.pad, self.mask)]
        return " ".join(self.tok.decode(ids, skip_special_tokens=True).split())

    # uniform interface used by train / revise
    def target_canvas(self, x):
        return self.canvas(x["target"], self.size(x))

    def draft_canvas(self, x):
        """(canvas, maskable) where maskable marks slots that carry draft tokens."""
        c = self.canvas(x["draft"], self.size(x))
        return c, [True] * len(c)


class AlignedCodec(Codec):
    """Alignment-preserving canvas: [lead gap] then for each draft token one token
    slot followed by `gap` insertion slots (the last token gets `tail` slots).
    Unchanged tokens stay in their own slot, deletions become NULL (<|endoftext|>),
    insertions fill gap slots, so nothing has to shift position."""

    def __init__(self, tok, gap, tail, max_prompt):
        super().__init__(tok, 0, max_prompt)
        self.gap, self.tail = gap, tail
        self.null = self.pad

    def _layout(self, d):
        pos, tpos, gpos = 0, [], []
        lead = list(range(0, self.gap)); pos = self.gap
        for i in range(len(d)):
            tpos.append(pos); pos += 1
            g = self.tail if i == len(d) - 1 else self.gap
            gpos.append(list(range(pos, pos + g))); pos += g
        return lead, tpos, gpos, pos

    def draft_ids(self, x):
        return self.tok(" " + x["draft"]).input_ids

    def target_canvas(self, x):
        import difflib
        d = self.draft_ids(x)
        t = self.tok(" " + x["target"]).input_ids
        lead, tpos, gpos, n = self._layout(d)
        c = [self.null] * n
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=d, b=t, autojunk=False).get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    c[tpos[i1 + k]] = d[i1 + k]
            elif tag in ("replace", "insert"):
                if tag == "insert":
                    slots = lead if i1 == 0 else gpos[i1 - 1]
                else:
                    slots = [p for i in range(i1, i2) for p in [tpos[i]] + gpos[i]]
                if j2 - j1 > len(slots):
                    return None  # needs more insertion room than the layout has
                for k, tokid in enumerate(t[j1:j2]):
                    c[slots[k]] = tokid
        return c

    def draft_canvas(self, x):
        d = self.draft_ids(x)
        lead, tpos, gpos, n = self._layout(d)
        c, maskable = [self.mask] * n, [False] * n
        for i, p in enumerate(tpos):
            c[p], maskable[p] = d[i], True
        return c, maskable

    def size(self, x):
        return self._layout(self.draft_ids(x))[3]

    def decode(self, ids):
        ids = [i for i in ids if i not in (self.null, self.mask, self.end)]
        return " ".join(self.tok.decode(ids, skip_special_tokens=True).split())


def make_codec(tok, a):
    if a.canvas == "aligned":
        return AlignedCodec(tok, a.gap, a.tail, a.max_prompt)
    return Codec(tok, a.slack, a.max_prompt)


def batchify(rows, pad):
    n = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (n - len(r)) for r in rows])
    att = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
    return ids, att


def train(a):
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    cd = make_codec(tok, a)
    model = A2DQwen3LMHeadModel.from_pretrained(a.model, dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    core = model  # LoRA layers are injected in place, so core.model / core.lm_head stay usable
    if a.lora:
        # A2D conversion of a plain AR checkpoint: the <|mask|> row is untrained -> init with the mean embedding
        from peft import LoraConfig, get_peft_model
        emb = model.get_input_embeddings().weight
        with torch.no_grad():
            if tok.mask_token_id is not None and a.init_mask:
                emb[tok.mask_token_id] = emb[:len(tok) - 300].mean(0)
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
    data = load(os.path.join(a.data, "train.jsonl"))
    n0 = len(data)
    data = [x for x in data if cd.target_canvas(x) is not None]
    print(f"[data] {len(data)}/{n0} samples fit the canvas layout", flush=True)
    rng = random.Random(a.seed)

    def collate(batch):
        rows, labs = [], []
        for x in batch:
            p = cd.prompt_ids(x)
            tgt = cd.target_canvas(x)
            n = len(tgt)
            if rng.random() < a.p_draft:
                t = rng.uniform(0, 0.5)
                dc, maskable = cd.draft_canvas(x)
                inp = [cd.mask if (mk and rng.random() < t) else d for d, mk in zip(dc, maskable)]
                lab = tgt
            else:
                t = rng.uniform(0.05, 1.0)
                m = [rng.random() < t for _ in tgt]
                if not any(m):
                    m[rng.randrange(n)] = True
                inp = [cd.mask if mi else ti for mi, ti in zip(m, tgt)]
                lab = [ti if mi else -100 for mi, ti in zip(m, tgt)]
            rows.append(p + inp)
            labs.append([-100] * len(p) + lab)
        ids, att = batchify(rows, cd.pad)
        n = ids.shape[1]
        lab = torch.tensor([l + [-100] * (n - len(l)) for l in labs])
        return ids, att, lab

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    n_batches = math.ceil(len(data) / a.bs)
    total = a.epochs * (n_batches // a.accum)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.cuda.amp.GradScaler(enabled=a.fp16)
    step = 0
    ck = os.path.join(a.out, "resume.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=not a.lora); opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"]); step = st["step"]
        print(f"[resume] from step {step}", flush=True)
    model.train()
    done = step * a.accum
    for ep in range(a.epochs):
        if done >= (ep + 1) * n_batches:
            continue
        order = list(range(len(data)))
        random.Random(a.seed + ep).shuffle(order)
        for i in range(max(0, done - ep * n_batches), n_batches):
            ids, att, lab = collate([data[j] for j in order[i * a.bs:(i + 1) * a.bs]])
            lab = lab.cuda()
            sel = lab != -100
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.fp16):
                h = core.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
                logits = core.lm_head(h[sel])  # only canvas positions with a loss
            loss = F.cross_entropy(logits.float(), lab[sel]) / a.accum
            scaler.scale(loss).backward()
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step(); step += 1
                if step % 20 == 0:
                    print(f"ep {ep} step {step}/{total} loss {loss.item() * a.accum:.4f}", flush=True)
                if step % a.save_every == 0:
                    os.makedirs(a.out, exist_ok=True)
                    torch.save({"model": {k: v for k, v in model.state_dict().items() if not a.lora or "lora_" in k}, "opt": opt.state_dict(), "sch": sch.state_dict(),
                                "scaler": scaler.state_dict(), "step": step}, ck + ".tmp")
                    os.replace(ck + ".tmp", ck)
    if a.lora:
        model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    if os.path.exists(ck):
        os.remove(ck)


@torch.no_grad()
def revise(model, cd, x, mode, K, tau):
    p = cd.prompt_ids(x)
    P = len(p)
    dc, _ = cd.draft_canvas(x)
    n = len(dc)
    if mode == "draftinit":
        canvas = torch.tensor(dc, device="cuda")
    else:
        canvas = torch.full((n,), cd.mask, device="cuda")
    pt = torch.tensor(p, device="cuda")
    nfe = 0
    for k in range(K):
        logits = model(input_ids=torch.cat([pt, canvas])[None]).logits[0, P:].float()
        nfe += 1
        conf, pred = logits.softmax(-1).max(-1)
        if mode == "draftinit":
            if k == 0 and cd.decode(pred.tolist()) == cd.decode(dc):
                return cd.decode(dc), nfe  # gate: nothing to change
            canvas = pred.clone()
            low = conf < tau  # remask uncertain slots and re-predict them
            if k == K - 1 or not low.any():
                break
            canvas[low] = cd.mask
        else:
            masked = canvas == cd.mask
            if not masked.any():
                break
            n_unmask = math.ceil(int(masked.sum()) / (K - k))
            conf = conf.masked_fill(~masked, -1)
            idx = conf.argsort(descending=True)[:n_unmask]
            canvas[idx] = pred[idx]
    return cd.decode(canvas.tolist()), nfe


def predict(a):
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    cd = make_codec(tok, a)
    model = A2DQwen3LMHeadModel.from_pretrained(a.ckpt, dtype=torch.float16).cuda().eval()
    data = load(a.inp)[: a.limit or None]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for x in data:
            torch.cuda.synchronize(); t0 = time.time()
            pred, nfe = revise(model, cd, x, a.mode, a.K, a.tau)
            torch.cuda.synchronize()
            f.write(json.dumps({**x, "pred": pred, "nfe": nfe, "sec": time.time() - t0},
                               ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--model", required=True)
    t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--bs", type=int, default=8); t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-5); t.add_argument("--p-draft", type=float, default=0.5)
    t.add_argument("--fp16", action="store_true"); t.add_argument("--save-every", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
    t.add_argument("--tokenizer", help="tokenizer with <|mask|> (for A2D conversion of a plain AR model)")
    t.add_argument("--init-mask", action="store_true", help="init the <|mask|> embedding with the mean embedding")
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True); p.add_argument("--inp", required=True)
    p.add_argument("--out", required=True); p.add_argument("--mode", choices=["draftinit", "scratch"],
                                                           default="draftinit")
    p.add_argument("--K", type=int, default=4); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tau", type=float, default=0.9, help="draftinit: remask slots below this confidence")
    for s in (t, p):
        s.add_argument("--slack", type=int, default=12); s.add_argument("--max-prompt", type=int, default=384)
        s.add_argument("--canvas", choices=["flat", "aligned"], default="flat")
        s.add_argument("--gap", type=int, default=2); s.add_argument("--tail", type=int, default=8)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
