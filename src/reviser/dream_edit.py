#!/usr/bin/env python3
"""Detect-then-infill DLM reviser (Dream-7B + LoRA): the target is the EDIT, not the sentence.

Word-level diff between draft and clean_target gives, per draft word:
  change  (word is replaced or deleted)      insert-after (new words go after it)
plus one lead insert (before the first word).

Stage 1 (detect): input = prompt + draft tokens. A small head on the DLM's last hidden state
  predicts per token [change, insert_after, insert_before]; word label = label of its tokens.
  Loss: BCE on draft tokens (all samples).
Stage 2 (infill): changed word spans (merged runs) are replaced by (n_tokens + G) [MASK]
  slots, each insertion point gets I [MASK] slots. The DLM fills the slots with the new
  tokens followed by NULL (<|endoftext|>) padding. Loss: CE on mask slots ONLY.
  Negatives: random correct word spans are masked too (target = the same words), so the
  infiller learns to restore correct text when detection fires wrongly.
Inference: 1 detect pass; if nothing fires (most windows) -> return draft (1 NFE);
  else build the masked canvas and fill it in S confidence-ordered steps.

  python dream_edit.py train --data data/clean_more --out ../ckpt/dream_edit
  python dream_edit.py predict --ckpt ../ckpt/dream_edit/final --inp data/clean_more/dev.jsonl \
      --out ../preds/dream_edit.th0.5.dev.jsonl --th 0.5
"""
import argparse
import difflib
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
# DLM backbone: Dream-7B (default) or a small block-diffusion DLM run with FULL bidirectional
# attention through the plain HF Qwen2/Qwen3 classes (weights are architecture-identical).
# All of them keep the AR-style shift (position i-1 predicts token i).
DLM = os.environ.get("DLM", "dream")
BASE, MASK = {
    "dream": (os.path.join(_M, "Dream-v0-Instruct-7B"), 151666),
    "fastdllm": (os.path.join(_M, "Fast_dLLM_v2_1.5B"), 151665),
    "sdar1.7": (os.path.join(_M, "SDAR-1.7B-Chat"), 151669),
    "sdar4": (os.path.join(_M, "SDAR-4B-Chat"), 151669),
}[DLM]
NULL = 151643
SYS = ("You revise live Chinese-to-English subtitles. Fix only real errors in the draft given the "
       "Chinese received so far; copy acceptable text exactly; never translate ahead of the draft.")


def prompt(tok, x):
    u = (f"Chinese so far: {x['src_prefix']}\nFinalized: {x['committed'] or '(none)'}\n"
         f"Draft: {x['draft']}\nCorrected draft:")
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": u}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class Words:
    """Draft words -> tokens (each word tokenized as ' '+w, so spans map cleanly)."""

    def __init__(self, tok, words):
        self.words = words
        self.tok_of = [tok(" " + w, add_special_tokens=False).input_ids for w in words]
        self.ids = [t for ts in self.tok_of for t in ts]
        self.word_of_tok = [i for i, ts in enumerate(self.tok_of) for _ in ts]


def word_edits(d, t):
    """d, t: word lists -> change[n], ins_after[n], ins_before, and replacement map.
    repl: list of (i1, i2, new_words) for change spans; ins: dict pos->new_words
    (pos = -1 for lead, else after word pos)."""
    n = len(d)
    change, ins_after, ins_before = [0] * n, [0] * n, 0
    spans, ins = [], {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=d, b=t, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            for i in range(i1, i2):
                change[i] = 1
            spans.append((i1, i2, t[j1:j2]))
        elif tag == "insert":
            if i1 == 0:
                ins_before = 1; ins[-1] = t[j1:j2]
            else:
                ins_after[i1 - 1] = 1; ins[i1 - 1] = t[j1:j2]
    return change, ins_after, ins_before, spans, ins


def build_canvas(tok, W, spans, ins, G, I):
    """Return canvas ids, list of (slot positions, target ids or None)."""
    in_span = {}
    for s in spans:
        for i in range(s[0], s[1]):
            in_span[i] = s
    canvas, slots = [], []

    def add_slots(k, new_words):
        pos = list(range(len(canvas), len(canvas) + k))
        canvas.extend([MASK] * k)
        tgt = None
        if new_words is not None:
            ids = [t for w in new_words for t in tok(" " + w, add_special_tokens=False).input_ids]
            if len(ids) > k:
                return False
            tgt = ids + [NULL] * (k - len(ids))
        slots.append((pos, tgt))
        return True

    if -1 in ins and not add_slots(I, ins[-1]):
        return None
    i = 0
    n = len(W.words)
    while i < n:
        if i in in_span:
            s = in_span[i]
            ntok = sum(len(W.tok_of[j]) for j in range(s[0], s[1]))
            if not add_slots(ntok + G, s[2]):
                return None
            last = s[1] - 1
            i = s[1]
        else:
            canvas.extend(W.tok_of[i])
            last = i
            i += 1
        if last in ins and not add_slots(I, ins[last]):
            return None
    return canvas, slots


class EditModel(nn.Module):
    def __init__(self, core, hidden):
        super().__init__()
        self.core = core
        self.head = nn.Linear(hidden, 3)

    def hidden(self, ids, am, pos):
        if DLM == "dream":
            return self.core.model(ids, am, pos)[0]
        if isinstance(am, str):  # "full": single unpadded sequence, bidirectional
            T = ids.shape[1]
            am = torch.ones((1, 1, T, T), dtype=torch.bool, device=ids.device)
            pos = torch.arange(T, device=ids.device)[None]
        return self.core.model(input_ids=ids, attention_mask=am, position_ids=pos).last_hidden_state


def load(lora_dir=None, max_mem="13GiB", skip0=False, train=False, lora_r=32):
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    n = torch.cuda.device_count()
    mm = {i: (("0GiB" if n > 2 else "8GiB") if (skip0 and i == 0 and n > 1) else max_mem) for i in range(n)}
    if DLM == "dream":
        model = AutoModel.from_pretrained(BASE, trust_remote_code=True, dtype=torch.float16,
                                          device_map="auto", max_memory=mm)
    else:
        model = load_plain(BASE, mm)
    if train:
        from peft import LoraConfig, get_peft_model
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        core = model.base_model.model
    elif lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir).merge_and_unload()
        core = model
    else:
        core = model
    last_dev = core.lm_head.weight.device
    em = EditModel(core, core.config.hidden_size)
    em.head.to(last_dev).float()
    if lora_dir and os.path.exists(os.path.join(lora_dir, "head.pt")):
        em.head.load_state_dict(torch.load(os.path.join(lora_dir, "head.pt"), map_location=last_dev, weights_only=True))
    return tok, model, em


def load_plain(path, mm):
    """Load a block-diffusion checkpoint into the plain HF Qwen2/Qwen3 class (sdpa, explicit 4D mask)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    cfg = json.load(open(os.path.join(path, "config.json")))
    q3 = "head_dim" in cfg or "sdar" in cfg.get("model_type", "").lower()
    C, M = (Qwen3Config, Qwen3ForCausalLM) if q3 else (Qwen2Config, Qwen2ForCausalLM)
    for k in ("auto_map", "architectures", "model_type"):
        cfg.pop(k, None)
    conf = C(**cfg)
    conf._attn_implementation = "sdpa"
    return M.from_pretrained(path, config=conf, dtype=torch.float16, device_map="auto", max_memory=mm)


def pad_batch(seqs, dev):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), NULL, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s); att[r, :len(s)] = 1
    ids, att = ids.to(dev), att.to(dev)
    am = (att[:, None, None, :].bool() & att[:, None, :, None].bool()) | torch.eye(T, dtype=torch.bool, device=dev)[None, None]
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids, am, pos


def make_example(tok, x, a, rng):
    d, t = x["draft"].split(), x["clean_target"].split()
    if not d:
        return None
    W = Words(tok, d)
    change, ins_after, ins_before, spans, ins = word_edits(d, t)
    p = tok(prompt(tok, x), add_special_tokens=False).input_ids
    # detection labels per token
    lab = [[change[w], ins_after[w], ins_before if w == 0 else 0] for w in W.word_of_tok]
    if a.alpha > 0 and "wp" in x:  # distillation: mix teacher word probabilities into the targets
        wp = x["wp"]
        lab = [[(1 - a.alpha) * l + a.alpha * wp[w][j] for j, l in enumerate(lab[k])]
               for k, w in enumerate(W.word_of_tok)]
    # negatives: random correct spans masked with identity target
    neg_spans = []
    if rng.random() < a.p_neg:
        free = [i for i in range(len(d)) if not change[i]]
        if free:
            i = rng.choice(free); L = rng.randint(1, 3)
            j = i
            while j < len(d) and j < i + L and not change[j]:
                j += 1
            neg_spans.append((i, j, d[i:j]))
    sp = sorted(spans + neg_spans)
    # drop overlapping (neg span adjacent to real span is fine; they never overlap by construction)
    cv = build_canvas(tok, W, sp, ins, a.G, a.I) if sp or ins else None
    if (sp or ins) and cv is None:
        return None
    return dict(p=p, draft=W.ids, lab=lab, canvas=cv)


def train(a):
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    tok, model, em = load(max_mem=a.max_mem, train=True, lora_r=a.lora)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "train.jsonl"), encoding="utf-8")]
    rng.shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    data = []
    for x in rows:
        e = make_example(tok, x, a, rng)
        if e and len(e["p"]) + len(e["draft"]) + a.I * 2 + 16 <= a.max_len:
            data.append(e)
    npos = sum(sum(l[0] for l in e["lab"]) for e in data); ntok = sum(len(e["lab"]) for e in data)
    nfill = sum(e["canvas"] is not None for e in data)
    print(f"{len(data)}/{len(rows)} usable; change-token rate {npos / ntok:.3f}; with infill {nfill}", flush=True)
    dev0 = next(model.parameters()).device
    hdev = em.head.weight.device
    params = [p for p in model.parameters() if p.requires_grad] + list(em.head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = len(data) // (a.bs * a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100, (s - a.start_step + 1) / 50 if a.start_step else 1) * max(0.05, 1 - s / max(1, steps)))
    scaler = torch.amp.GradScaler()
    posw = torch.tensor([a.pos_weight] * 3, device=hdev)
    os.makedirs(a.out, exist_ok=True)
    step, t0, rd, rf, ema, skipped, did_bwd = 0, time.time(), 0.0, 0.0, None, 0, False
    if a.init:  # resume: LoRA + head weights, then fast-forward the schedule and batch order
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(os.path.join(a.init, "adapter_model.safetensors")))
        em.head.load_state_dict(torch.load(os.path.join(a.init, "head.pt"), map_location=hdev, weights_only=True))
        for _ in range(a.start_step):
            sched.step()
        print(f"resumed from {a.init} at step {a.start_step}", flush=True)
    model.train()
    for ep in range(a.epochs):
        order = sorted(range(len(data)), key=lambda i: len(data[i]["p"]) + len(data[i]["draft"]) + rng.random() * 30)
        batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
        rng.shuffle(batches)
        for bi, b in enumerate(batches):
            if ep == 0 and bi < a.start_step * a.accum:
                if (bi + 1) % a.accum == 0:
                    step += 1
                continue
            ex = [data[i] for i in b]
            # ---- detect
            seqs = [e["p"] + e["draft"] for e in ex]
            ids, am, pos = pad_batch(seqs, dev0)
            with torch.autocast("cuda", dtype=torch.float16):
                h = em.hidden(ids, am, pos)
            hs, ls = [], []
            for r, e in enumerate(ex):
                P = len(e["p"])
                hs.append(h[r, P:P + len(e["draft"])]); ls.extend(e["lab"])
            z = em.head(torch.cat(hs).float())
            ld = F.binary_cross_entropy_with_logits(z, torch.tensor(ls, dtype=torch.float, device=hdev), pos_weight=posw)
            # ---- infill (only samples with a canvas)
            fx = [e for e in ex if e["canvas"] is not None]
            lf = torch.zeros((), device=hdev)
            if fx:
                seqs = [e["p"] + e["canvas"][0] for e in fx]
                ids, am, pos = pad_batch(seqs, dev0)
                with torch.autocast("cuda", dtype=torch.float16):
                    h = em.hidden(ids, am, pos)
                hs, ts = [], []
                for r, e in enumerate(fx):
                    P = len(e["p"])
                    for slot_pos, tgt in e["canvas"][1]:
                        for q, tt in zip(slot_pos, tgt):
                            hs.append(h[r, P + q - 1]); ts.append(tt)  # Dream: position q-1 predicts token q
                lg = model_lm_head(em)(torch.stack(hs)).float()
                lf = F.cross_entropy(lg, torch.tensor(ts, device=lg.device)).to(hdev)
            loss = ld + a.w_fill * lf
            lv = loss.item()
            # spike guard: skip micro-batches whose loss is non-finite or far above the running mean
            if not math.isfinite(lv) or (ema is not None and step > 200 and lv > a.spike * ema):
                skipped += 1
                del loss, h
                rd += ld.item() if math.isfinite(ld.item()) else 0; rf += 0
            else:
                ema = lv if ema is None else 0.98 * ema + 0.02 * lv
                scaler.scale(loss / a.accum).backward()
                rd += ld.item(); rf += lf.item()
                did_bwd = True
            if (bi + 1) % a.accum == 0:
                if did_bwd:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, a.clip)
                    scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True); sched.step(); did_bwd = False
                step += 1
                if step % 20 == 0:
                    k = 20 * a.accum
                    print(f"ep {ep} step {step}/{steps} detect {rd / k:.4f} fill {rf / k:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} skipped {skipped} {time.time() - t0:.0f}s", flush=True)
                    rd = rf = 0.0
                if step % a.save_every == 0:
                    save(model, em, os.path.join(a.out, f"step{step}"))
                if a.max_steps and step >= a.max_steps:
                    break
        if a.max_steps and step >= a.max_steps:
            break
    save(model, em, os.path.join(a.out, "final"))
    print("TRAIN_DONE", flush=True)


def model_lm_head(em):
    return em.core.lm_head


def save(model, em, d):
    model.save_pretrained(d)
    torch.save(em.head.state_dict(), os.path.join(d, "head.pt"))


class DreamEditReviser:
    def __init__(self, ckpt, th=0.5, th_ins=None, S=2, G=3, I=6, skip0=True, margin=None):
        self.margin = margin
        self.tok, self.model, self.em = load(ckpt, skip0=skip0)
        self.model.eval()
        self.dev = next(self.model.parameters()).device
        self.th, self.th_ins, self.S, self.G, self.I = th, th_ins if th_ins is not None else th, S, G, I

    @torch.no_grad()
    def detect(self, x):
        d = x["draft"].split()
        W = Words(self.tok, d)
        p = self.tok(prompt(self.tok, x), add_special_tokens=False).input_ids
        ids, am, pos = pad_batch([p + W.ids], self.dev)
        h = self.em.hidden(ids, am, pos)[0, len(p):]
        pr = torch.sigmoid(self.em.head(h.float())).cpu()
        n = len(d)
        wp = torch.zeros(n, 3)
        for k, w in enumerate(W.word_of_tok):
            wp[w] = torch.maximum(wp[w], pr[k])
        return d, W, p, wp

    @torch.no_grad()
    def __call__(self, x):
        d, W, p, wp = self.detect(x)
        if not d:
            return x["draft"], 1
        change = [int(wp[i, 0] >= self.th) for i in range(len(d))]
        ins = {}
        if wp[0, 2] >= self.th_ins:
            ins[-1] = []
        for i in range(len(d)):
            if wp[i, 1] >= self.th_ins:
                ins[i] = []
        spans, i = [], 0
        while i < len(d):
            if change[i]:
                j = i
                while j < len(d) and change[j]:
                    j += 1
                spans.append((i, j, d[i:j])); i = j
            else:
                i += 1
        if not spans and not ins:
            return x["draft"], 1
        bc = build_canvas(self.tok, W, spans, ins, self.G, self.I)
        if bc is None:  # original span longer than its slots (cannot happen: ntok+G) -> keep draft
            return x["draft"], 1
        canvas, slots = bc  # slot targets = ORIGINAL tokens (+NULL pad); used for self-verification
        P = len(p)
        lp0 = None
        seq = torch.tensor([p + canvas], device=self.dev)
        allpos = [P + q for sp, _ in slots for q in sp]
        nfe, per = 1, max(1, math.ceil(len(allpos) / self.S))
        todo = set(allpos)
        while todo:
            h = self.em.hidden(seq, "full", None)[0]
            idx = sorted(todo)
            lg = self.em.core.lm_head(h[[q - 1 for q in idx]]).float()
            conf, pred = lg.softmax(-1).max(-1)
            if lp0 is None:
                lp0 = dict(zip(idx, lg.log_softmax(-1)))
            nfe += 1
            order = conf.argsort(descending=True)[:per].tolist()
            for o in order:
                seq[0, idx[o]] = pred[o]
                todo.discard(idx[o])
        if self.margin is not None:
            # self-verification: keep an edit only if the DLM (all slots masked) prefers the
            # new fill over the original tokens by > margin nats; otherwise revert to original
            for sp, old in slots:
                new = [seq[0, P + q].item() for q in sp]
                if new == old:
                    continue
                gain = sum(float(lp0[P + q][n] - lp0[P + q][o]) for q, n, o in zip(sp, new, old))
                if gain < self.margin:
                    for q, o in zip(sp, old):
                        seq[0, P + q] = o
        out = [t for t in seq[0, P:].tolist() if t not in (NULL, MASK)]
        pred = " ".join(self.tok.decode(out, skip_special_tokens=True).split())
        return (pred if pred else x["draft"]), nfe


def predict(a):
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    r = DreamEditReviser(a.ckpt, a.th, a.th_ins, a.S, a.G, a.I, skip0=False, margin=a.margin)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.dump_probs:
        # cheap threshold sweep: store word probabilities, no infill
        with open(a.out, "w", encoding="utf-8") as f:
            for x in data:
                d, W, p, wp = r.detect(x)
                f.write(json.dumps({**x, "wp": wp.tolist()}, ensure_ascii=False) + "\n")
        return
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
    t.add_argument("--G", type=int, default=3); t.add_argument("--I", type=int, default=6)
    t.add_argument("--p-neg", type=float, default=0.3); t.add_argument("--pos-weight", type=float, default=3.0)
    t.add_argument("--w-fill", type=float, default=1.0)
    t.add_argument("--alpha", type=float, default=0.0, help="weight of teacher detect probs (x['wp'])")
    t.add_argument("--init", default=None); t.add_argument("--start-step", type=int, default=0)
    t.add_argument("--spike", type=float, default=3.0); t.add_argument("--clip", type=float, default=0.5)
    t.add_argument("--limit", type=int, default=0); t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--save-every", type=int, default=1000); t.add_argument("--max-mem", default="13GiB")
    t.add_argument("--seed", type=int, default=0)
    p = sp.add_parser("predict")
    p.add_argument("--ckpt", required=True); p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--th", type=float, default=0.5); p.add_argument("--th-ins", type=float, default=None)
    p.add_argument("--S", type=int, default=2); p.add_argument("--G", type=int, default=3); p.add_argument("--I", type=int, default=6)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--dump-probs", action="store_true")
    p.add_argument("--margin", type=float, default=None)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
