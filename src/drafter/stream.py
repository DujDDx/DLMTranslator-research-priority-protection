#!/usr/bin/env python3
"""End-to-end streaming simulation: wait-k drafter (+ optional reviser).

Source arrives `--stride` characters at a time. At every step:
  1. (optional) the reviser looks at the last W words of the displayed text and
     may edit them given the new source prefix;
  2. the drafter appends words until the displayed length reaches the wait-k
     budget floor(max(0, g - k) * ratio) (at source end: until EOS).
Every step is logged with its displayed text and compute times so that quality,
erasure (NE), RAL and computation-aware latency can be computed afterwards
(see stream_metrics.py).

  python stream.py --test data/test.jsonl --adapter ../ckpt/drafter_lora/adapter --k 4 \
      --out ../stream/k4_none.jsonl
  python stream.py ... --reviser diff --reviser-ckpt ../ckpt/diffA_big --K 2
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reviser"))
from train_drafter import drafter_prompt, load_style  # noqa: E402


class WordStop(StoppingCriteria):
    """Stop once the generated text contains more than `need` complete words."""

    def __init__(self, tok, start, need):
        self.tok, self.start, self.need = tok, start, need

    def __call__(self, ids, scores, **kw):
        text = self.tok.decode(ids[0, self.start:], skip_special_tokens=True)
        n = len(text.split()) - (1 if text and not text[0].isspace() else 0)  # glued piece is not a new word
        return n > self.need


class Drafter:
    def __init__(self, base, adapter, device="cuda"):
        from peft import PeftModel
        self.tok = AutoTokenizer.from_pretrained(base)
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16).to(device)
        self.model = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
        self.device = device
        self.style = load_style(adapter)

    @torch.no_grad()
    def extend(self, src, complete, shown, need):
        """Return (new_words, finished, glue). need=None means 'until EOS'.
        glue = text continuing the last shown word (e.g. punctuation), to be attached to it."""
        prompt = drafter_prompt(src, complete, " ".join(shown), self.style)
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        max_new = 200 if need is None else 3 * need + 8
        stop = StoppingCriteriaList([WordStop(self.tok, ids.shape[1], need)]) if need is not None else None
        out = self.model.generate(ids, max_new_tokens=max_new, do_sample=False, stopping_criteria=stop,
                                  pad_token_id=self.tok.eos_token_id)
        gen = out[0, ids.shape[1]:]
        finished = bool((gen == self.tok.eos_token_id).any())
        text = self.tok.decode(gen, skip_special_tokens=True).split("\n")[0]
        words = text.split()
        glue = ""
        if shown and words and text and not text[0].isspace():
            glue, words = words[0], words[1:]
        if need is not None and not finished:
            words = words[:need]  # drop the possibly unfinished (need+1)-th word
        return words, finished, glue


class EncDecDrafter:
    """Off-the-shelf encoder-decoder MT model (Marian opus-mt / NLLB) as the wait-k drafter:
    encode the source prefix, force the shown words as the decoder prefix, greedily continue."""

    def __init__(self, path, device="cuda"):
        from transformers import AutoModelForSeq2SeqLM
        self.nllb = "nllb" in path.lower()
        kw = dict(src_lang="zho_Hans", tgt_lang="eng_Latn") if self.nllb else {}
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float16).to(device).eval()
        self.device = device
        self.prefix0 = [self.model.config.decoder_start_token_id] + (
            [self.tok.convert_tokens_to_ids("eng_Latn")] if self.nllb else [])
        self.eos = self.tok.eos_token_id
        # tokens that close a sentence; suppressed while the source is still incomplete (ENCDEC_NOCLOSE=1)
        self.noclose = os.environ.get("ENCDEC_NOCLOSE") == "1"
        V = self.tok.get_vocab()
        self.closers = [self.eos] + [i for t, i in V.items() if t.replace("\u2581", "").strip() in {".", "!", "?", "...", "\u3002"}]

    def _cont(self, tgt, gen):
        prev = self.tok.decode(tgt, skip_special_tokens=True)
        full = self.tok.decode(tgt + gen, skip_special_tokens=True)
        return full[len(prev):] if full.startswith(prev) else " " + self.tok.decode(gen, skip_special_tokens=True)

    @torch.no_grad()
    def ssbd(self, src, draft, beta=0.2):
        """Self-Speculative Biased Decoding (Zeng et al. 2025, arXiv 2509.21740), greedy:
        verify the previous output `draft` (token ids) in one teacher-forced pass, accept y_i while
        y_i == argmax((1-beta)*p_i + beta*onehot(y_i)), then decode autoregressively from the first rejection."""
        enc = self.tok(src, return_tensors="pt").to(self.device)
        d = 0
        if draft:
            dec = torch.tensor([self.prefix0 + draft], device=self.device)
            P0 = len(self.prefix0)
            p = torch.softmax(self.model(**enc, decoder_input_ids=dec).logits[0, P0 - 1:P0 - 1 + len(draft)].float(), -1)
            for i, y in enumerate(draft):
                q = p[i] * (1 - beta); q[y] += beta
                if int(q.argmax()) != y:
                    break
                d += 1
        acc = draft[:d]
        dec = torch.tensor([self.prefix0 + acc], device=self.device)
        out = self.model.generate(**enc, decoder_input_ids=dec, max_new_tokens=200, num_beams=1, do_sample=False)
        gen = out[0, dec.shape[1]:].tolist()
        if self.eos in gen:
            gen = gen[: gen.index(self.eos)]
        gen = [t for t in gen if t != self.tok.pad_token_id]
        return acc + gen, d

    def words(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True).split()

    @torch.no_grad()
    def extend(self, src, complete, shown, need):
        enc = self.tok(src, return_tensors="pt").to(self.device)
        tgt = self.tok(text_target=" ".join(shown), add_special_tokens=False).input_ids if shown else []
        dec = torch.tensor([self.prefix0 + tgt], device=self.device)
        P = dec.shape[1]
        outer = self

        class Stop(StoppingCriteria):
            def __call__(self, ids, scores, **kw):
                t = outer._cont(tgt, ids[0, P:].tolist())
                return len(t.split()) - (1 if shown and t and not t[0].isspace() else 0) > need

        max_new = 200 if need is None else 3 * need + 8
        out = self.model.generate(**enc, decoder_input_ids=dec, max_new_tokens=max_new, num_beams=1,
                                  do_sample=False, stopping_criteria=StoppingCriteriaList([Stop()]) if need is not None else None,
                                  **({"suppress_tokens": self.closers} if self.noclose and not complete else {}))
        gen = out[0, P:].tolist()
        finished = self.eos in gen
        if finished:
            gen = gen[: gen.index(self.eos)]
        text = self._cont(tgt, gen) if shown else " " + self.tok.decode(gen, skip_special_tokens=True)
        words = text.split()
        glue = ""
        if shown and words and text and not text[0].isspace():
            glue, words = words[0], words[1:]
        if need is not None and not finished:
            words = words[:need]
        return words, finished, glue


class DiffReviser:
    def __init__(self, ckpt, K, tau, gap, tail):
        from diff_reviser import A2DQwen3LMHeadModel, AlignedCodec, revise
        from transformers import Qwen2TokenizerFast
        tok = Qwen2TokenizerFast.from_pretrained(ckpt)
        self.cd = AlignedCodec(tok, gap, tail, 384)
        self.model = A2DQwen3LMHeadModel.from_pretrained(ckpt, dtype=torch.float16).cuda().eval()
        self.K, self.tau, self._revise = K, tau, revise

    def __call__(self, x):
        return self._revise(self.model, self.cd, x, "draftinit", self.K, self.tau)


class ARReviser:
    def __init__(self, ckpt):
        from ar_reviser import prompt
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float16).cuda().eval()
        self.prompt = prompt

    @torch.no_grad()
    def __call__(self, x):
        enc = self.tok(self.prompt(x), return_tensors="pt").to("cuda")
        out = self.model.generate(**enc, max_new_tokens=64, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        g = out[0, enc.input_ids.shape[1]:]
        pred = self.tok.decode(g, skip_special_tokens=True).strip().split("\n")[0]
        return " ".join(pred.split()), len(g)


class LLMReviser:
    """Upper bound: the label LLM itself (annotate.py prompt) used as the reviser."""
    def __init__(self, ckpt):
        from annotate import build, clean, strip_tail_extension
        self.build, self.clean, self.strip = build, clean, strip_tail_extension
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        n = torch.cuda.device_count()
        mm = {i: ("14GiB" if (i > 0 or n == 1) else "0GiB") for i in range(n)}
        self.model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float16,
                                                          device_map="auto", max_memory=mm).eval()

    @torch.no_grad()
    def __call__(self, x):
        enc = self.tok(self.build(self.tok, x), return_tensors="pt").to(self.model.device)
        dlen = len(self.tok(" " + x["draft"]).input_ids)
        out = self.model.generate(**enc, max_new_tokens=dlen + 24, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.pad_token_id)
        g = out[0, enc.input_ids.shape[1]:]
        pred = self.strip(x["draft"], self.clean(self.tok.decode(g, skip_special_tokens=True)))
        return (pred if pred else x["draft"]), len(g)


def timed(fn, *a):
    torch.cuda.synchronize(); t0 = time.time()
    r = fn(*a)
    torch.cuda.synchronize()
    return r, time.time() - t0


def run_baseline(zh, drafter, a):
    """Baseline policies with a full-sentence (offline) MT model, no reviser.
    retrans : re-translate the whole source prefix from scratch every step; show it minus the last
              --mask words while the source is incomplete (mask 0 = plain re-translation, Arivazhagan+ 2020).
    la2     : local agreement (Polak+ 2022): continue from the committed prefix, commit the longest
              common prefix of the last two hypotheses; append-only (no flicker)."""
    units = [c for c in zh if not c.isspace()]
    n = len(units)
    gs = list(range(a.stride, n, a.stride)) + [n]
    steps, committed, prev = [], [], None
    for g in gs:
        complete = g == n
        src = "".join(units[:g])
        if a.policy == "ssbd":
            (ids, _), t_dr = timed(drafter.ssbd, src, prev or [], a.beta)
            prev = ids  # the full output stays the internal draft (display-only masking)
            new = drafter.words(ids)
            shown = new if complete or a.mask == 0 else drafter.words(ids[:max(0, len(ids) - a.mask)])
        elif a.policy == "retrans":
            (new, _, _), t_dr = timed(drafter.extend, src, complete, [], None)
            shown = new if complete or a.mask == 0 else new[:max(0, len(new) - a.mask)]
        else:
            (new, _, _), t_dr = timed(drafter.extend, src, complete, committed, None)
            full = committed + new
            if complete:
                committed = full
            elif prev is not None:
                j = len(committed)
                while j < min(len(full), len(prev)) and full[j] == prev[j]:
                    j += 1
                committed = full[:j]
            prev = full
            shown = committed
        steps.append({"g": g, "shown": " ".join(shown), "t_drafter": t_dr, "t_reviser": 0.0,
                      "revised": False, "nfe": 0, "n_new": len(new)})
    return steps


def run_sentence(zh, drafter, reviser, a):
    if a.policy != "waitk":
        return run_baseline(zh, drafter, a)
    units = [c for c in zh if not c.isspace()]
    n = len(units)
    shown, steps, finished = [], [], False
    births, prev = [], []  # (step, g) at which each shown word appeared (prefix-stable since)
    gs = list(range(a.stride, n, a.stride)) + [n]
    def revise(si, g, src, complete):
        nonlocal shown, finished
        ws = max(0, len(shown) - a.window)
        x = {"src_prefix": src, "committed": " ".join(shown[:ws]), "draft": " ".join(shown[ws:])}
        if getattr(reviser, "stream_feats", False):
            x.update(complete=complete, age=[si - b[0] for b in births[ws:]], stale=[g - b[1] for b in births[ws:]])
        (pred, nfe), t_rev = timed(reviser, x)
        revised = False
        if pred.split() != shown[ws:]:
            shown = shown[:ws] + pred.split()
            revised = True
            finished = False
        return t_rev, revised, nfe

    def draft(src, complete, g):
        nonlocal shown, finished
        need = None if complete else max(0, int((g - a.k) * a.ratio)) - len(shown)
        t_dr, new = 0.0, []
        if (need is None and not finished) or (need is not None and need > 0):
            (new, finished, glue), t_dr = timed(drafter.extend, src, complete, shown, need)
            finished = finished and complete  # EOS on a source prefix must not block translating the rest
            if glue:
                shown = shown[:-1] + [shown[-1] + glue]
            shown = shown + new
        return t_dr, new

    def record(si, g, **kw):
        nonlocal births, prev
        lcp = 0
        while lcp < min(len(shown), len(prev)) and shown[lcp] == prev[lcp]:
            lcp += 1
        births = births[:lcp] + [(si, g)] * (len(shown) - lcp); prev = list(shown)
        steps.append({"g": g, "shown": " ".join(shown), **kw})

    for si, g in enumerate(gs):
        complete = g == n
        src = "".join(units[:g])
        if a.order == "dr":
            # draft-then-revise: drafter words are displayed at once; the DLM then revises the window
            # *including* the fresh words under the same source prefix and the display is updated again
            t_dr, new = draft(src, complete, g)
            record(si, g, t_drafter=t_dr, t_reviser=0.0, revised=False, nfe=0, n_new=len(new), sub="d")
            if reviser is not None and shown and (new or complete or not a.rev_only_new):
                t_rev, revised, nfe = revise(si, g, src, complete)
                record(si, g, t_drafter=0.0, t_reviser=t_rev, revised=revised, nfe=nfe, n_new=0, sub="r")
                if revised and complete and not finished:
                    t_dr, new = draft(src, complete, g)   # revision reopened the end: let the drafter close it
                    if new:
                        record(si, g, t_drafter=t_dr, t_reviser=0.0, revised=False, nfe=0, n_new=len(new), sub="d")
            continue
        t_rev, revised, nfe = 0.0, False, 0
        if reviser is not None and shown:
            t_rev, revised, nfe = revise(si, g, src, complete)
        t_dr, new = draft(src, complete, g)
        record(si, g, t_drafter=t_dr, t_reviser=t_rev, revised=revised, nfe=nfe, n_new=len(new))
    if a.final_rev and reviser is not None and shown and steps[-1]["n_new"] > 0:
        # the tail the drafter appends at sentence end has never been revised: extra passes (complete=True),
        # optionally with their own window / detection threshold, until nothing changes (<= final_iters)
        r2 = getattr(reviser, "r", None); th0 = getattr(r2, "th", None)
        if a.final_th is not None and r2 is not None:
            r2.th = r2.th_ins = a.final_th
        fw = a.final_window or a.window
        for it in range(a.final_iters):
            ws = max(0, len(shown) - fw)
            x = {"src_prefix": "".join(units), "committed": " ".join(shown[:ws]), "draft": " ".join(shown[ws:])}
            if getattr(reviser, "stream_feats", False):
                x.update(complete=True, age=[len(gs) - b[0] for b in births[ws:]], stale=[n - b[1] for b in births[ws:]])
            (pred, nfe), t_rev = timed(reviser, x)
            revised = pred.split() != shown[ws:]
            if revised:
                old = shown; shown = shown[:ws] + pred.split()
                l = 0
                while l < min(len(old), len(shown)) and old[l] == shown[l]:
                    l += 1
                births = births[:l] + [(len(gs), n)] * (len(shown) - l)
            steps.append({"g": n, "shown": " ".join(shown), "t_drafter": 0.0, "t_reviser": t_rev,
                          "revised": revised, "nfe": nfe, "n_new": 0})
            if not revised:
                break
        if th0 is not None:
            r2.th = th0; r2.th_ins = th0
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--encdec", default=None, help="path of an encoder-decoder MT model used as drafter")
    ap.add_argument("--k", type=int, default=4, help="wait-k lag in source characters")
    ap.add_argument("--policy", choices=["waitk", "retrans", "la2", "ssbd"], default="waitk")
    ap.add_argument("--mask", type=int, default=0, help="retrans: hide the last N words (ssbd: N tokens) while source is incomplete")
    ap.add_argument("--beta", type=float, default=0.2, help="ssbd bias")
    ap.add_argument("--ratio", type=float, default=0.62, help="target words per source character")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--final-rev", action="store_true", help="revise once more after the drafter finishes the sentence")
    ap.add_argument("--final-th", type=float, default=None, help="detection threshold for the final pass(es)")
    ap.add_argument("--final-window", type=int, default=0, help="window (words) for the final pass(es); 0 = --window")
    ap.add_argument("--final-iters", type=int, default=1, help="max final passes (stop when unchanged)")
    ap.add_argument("--reviser", choices=["none", "diff", "ar", "llm", "dlm", "dreamft", "dreamedit", "v2"], default="none")
    ap.add_argument("--reviser-ckpt")
    ap.add_argument("--K", type=int, default=2); ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--gap", type=int, default=2); ap.add_argument("--tail", type=int, default=8)
    ap.add_argument("--dlm-kind", choices=["dream", "llada"], default="dream")
    ap.add_argument("--dlm-steps", type=int, default=16)
    ap.add_argument("--th", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--rev-dec", default="topk", choices=["topk", "slot", "slotdd", "conf"], help="v2 infill decoding")
    ap.add_argument("--rev-tau", type=float, default=0.9, help="confidence for parallel commits (slot/conf decoding)")
    ap.add_argument("--rev-gate", type=float, default=None, help="drafter-verified acceptance margin (nats)")
    ap.add_argument("--rev-gate-mode", default="mean", choices=["mean", "min"])
    ap.add_argument("--order", choices=["rd", "dr"], default="rd", help="rd: revise then draft (display once per step); dr: draft, display, revise, display")
    ap.add_argument("--rev-only-new", action="store_true", help="dr order: call the reviser only on steps where the drafter added words")
    ap.add_argument("--rev-skip", type=float, default=None, help="skip the DLM when every window word's min drafter logprob > this")
    ap.add_argument("--rev-nocjk", action="store_true", help="ban CJK tokens in v2 infill")
    ap.add_argument("--rev-R", type=int, default=2, help="v2 self-correction rounds")
    ap.add_argument("--null-bias", type=float, default=0.0, help="v2: subtract from NULL logit at infill")
    ap.add_argument("--rev-S", type=int, default=2, help="infill steps of the dreamedit reviser")
    ap.add_argument("--dlm-mode", choices=["mask", "draft"], default="draft")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: only process sentences with index %% n == i")
    ap.add_argument("--skip", nargs="*", default=[], help="jsonl files whose ids are already done")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = [json.loads(l) for l in open(a.test, encoding="utf-8")][: a.limit or None]
    si, sn = map(int, a.shard.split("/"))
    data = [x for i, x in enumerate(data) if i % sn == si]
    drafter = EncDecDrafter(a.encdec) if a.encdec else Drafter(a.base, a.adapter)
    reviser = None
    if a.reviser == "diff":
        reviser = DiffReviser(a.reviser_ckpt, a.K, a.tau, a.gap, a.tail)
    elif a.reviser == "ar":
        reviser = ARReviser(a.reviser_ckpt)
    elif a.reviser == "llm":
        reviser = LLMReviser(a.reviser_ckpt)
    elif a.reviser == "dlm":
        from dlm_zeroshot import DLMReviser
        reviser = DLMReviser(a.dlm_kind, a.reviser_ckpt, a.dlm_steps)
    elif a.reviser == "dreamft":
        from dream_ft import DreamFTReviser
        reviser = DreamFTReviser(a.reviser_ckpt, a.dlm_mode, a.dlm_steps, a.K, a.tau)
    elif a.reviser == "dreamedit":
        from dream_edit import DreamEditReviser
        reviser = DreamEditReviser(a.reviser_ckpt, a.th, margin=a.margin, S=a.rev_S)
    elif a.reviser == "v2":
        from dream_edit2 import StreamReviser2
        reviser = StreamReviser2(a.reviser_ckpt, a.th, S=a.rev_S, R=a.rev_R, null_bias=a.null_bias, dec=a.rev_dec, tau=a.rev_tau, gate=a.rev_gate, gate_mode=a.rev_gate_mode, nocjk=a.rev_nocjk, skip=a.rev_skip)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")}
    for p in a.skip:
        if os.path.exists(p):
            done |= {json.loads(l)["id"] for l in open(p, encoding="utf-8")}
    with open(a.out, "a", encoding="utf-8") as f:
        for x in data:
            if x["id"] in done:
                continue
            steps = run_sentence(x["zh"], drafter, reviser, a)
            f.write(json.dumps({**x, "k": a.k, "reviser": a.reviser, "steps": steps}, ensure_ascii=False) + "\n")
            f.flush()
    if hasattr(reviser, "n_skip"):
        import statistics as st
        q = sorted(reviser.minev)
        qs = [round(q[int(len(q) * t)], 2) for t in (0.1, 0.25, 0.5, 0.75, 0.9)] if q else []
        print(f"reviser calls {reviser.n_call} skipped {reviser.n_skip} minev quantiles(10/25/50/75/90) {qs}", flush=True)


if __name__ == "__main__":
    main()
