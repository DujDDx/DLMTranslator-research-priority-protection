#!/usr/bin/env python3
"""Zero-shot pretrained diffusion LMs (Dream-7B / LLaDA-8B) as the reviser.

The reviser prompt is the annotate.py prompt (same task the 8B labeler solved).
The answer region is L = len(draft tokens) + PAD masked positions, decoded by
confidence-based parallel unmasking (top-n most confident masked positions are
committed each step, n = ceil(L / steps)).

  # offline on the clean test windows (evaluate.py-compatible output)
  python dlm_zeroshot.py --kind dream --model ../models/Dream-v0-Instruct-7B \
      --inp data/clean_wmt18/test.jsonl --out ../preds/dream_zs.S16.test.jsonl --steps 16
"""
import argparse
import json
import math
import os
import time

import torch
from transformers import AutoModel, AutoTokenizer

from annotate import build, clean, strip_tail_extension

KIND = {
    # mask id, logits shifted like AR (Dream predicts token i at position i-1)
    "dream": dict(mask=151666, shift=True),
    "llada": dict(mask=126336, shift=False),
}


class DLMReviser:
    def __init__(self, kind, path, steps=16, pad=8, skip_gpu0=True):
        self.kind, self.cfg, self.steps, self.pad = kind, KIND[kind], steps, pad
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        n = torch.cuda.device_count()
        mm = {i: ("0GiB" if (skip_gpu0 and i == 0 and n > 1) else "14GiB") for i in range(n)}
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float16,
                                               device_map="auto", max_memory=mm).eval()
        self.dev = next(self.model.parameters()).device
        stop = {self.tok.eos_token_id}
        for t in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"]:
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                stop.add(i)
        self.stop = stop

    def logits(self, x):
        if self.kind == "dream":
            lg = self.model(x, "full", None).logits
        else:
            lg = self.model(x).logits
        if self.cfg["shift"]:
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
        return lg

    @torch.no_grad()
    def __call__(self, x):
        prompt = build(self.tok, x)
        p = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.dev)
        L = len(self.tok(" " + x["draft"], add_special_tokens=False).input_ids) + self.pad
        mask = self.cfg["mask"]
        seq = torch.cat([p, torch.full((1, L), mask, dtype=torch.long, device=self.dev)], 1)
        P = p.shape[1]
        per = max(1, math.ceil(L / self.steps))
        nfe = 0
        while (seq[0, P:] == mask).any():
            lg = self.logits(seq)[0, P:].float()
            nfe += 1
            conf, pred = lg.softmax(-1).max(-1)
            m = seq[0, P:] == mask
            conf[~m] = -1
            k = min(per, int(m.sum()))
            idx = conf.topk(k).indices
            seq[0, P + idx] = pred[idx]
            # early exit: a stop token is fixed and everything before it is decoded
            ans = seq[0, P:].tolist()
            cut = next((j for j, t in enumerate(ans) if t in self.stop), None)
            if cut is not None and mask not in ans[:cut]:
                break
        ans = seq[0, P:].tolist()
        cut = next((j for j, t in enumerate(ans) if t in self.stop or t == mask), len(ans))
        out = clean(self.tok.decode(ans[:cut], skip_special_tokens=True))
        pred = strip_ext(x["draft"], strip_tail_extension(x["draft"], out))
        return (pred if pred else x["draft"]), nfe


def _n(w):
    return "".join(c for c in w.lower() if c.isalnum())


def strip_ext(draft, out):
    """Drop words appended after the draft's end; compares words without punctuation, and
    keeps the draft's own last-word form if only trailing punctuation was added to it."""
    import difflib
    d, o = draft.split(), out.split()
    if not d:
        return ""
    ops = difflib.SequenceMatcher(a=[_n(w) for w in d], b=[_n(w) for w in o], autojunk=False).get_opcodes()
    if ops and ops[-1][0] == "insert" and ops[-1][1] == len(d):
        o = o[: ops[-1][3]]
        if o and _n(o[-1]) == _n(d[-1]):
            o[-1] = d[-1]
    return " ".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KIND), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    r = DLMReviser(a.kind, a.model, a.steps, a.pad, skip_gpu0=False)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = len(open(a.out).readlines()) if os.path.exists(a.out) else 0
    with open(a.out, "a", encoding="utf-8") as f:
        for i, x in enumerate(data[done:], done):
            torch.cuda.synchronize(); t0 = time.time()
            pred, nfe = r(x)
            torch.cuda.synchronize()
            f.write(json.dumps({**x, "pred": pred, "nfe": nfe, "sec": time.time() - t0},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i < 5 or i % 100 == 0:
                print(i, nfe, f"{time.time() - t0:.2f}s", "|", x["draft"], "=>", pred, flush=True)


if __name__ == "__main__":
    main()
