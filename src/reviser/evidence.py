#!/usr/bin/env python3
"""Drafter-side evidence for reviser v2 (one teacher-forced pass of the wait-k drafter, ~= SSBD's verify pass).

Given (src_prefix, committed, draft) the drafter re-scores the displayed text under the CURRENT source
prefix and returns
  ev:  per draft word [mean token logprob, min token logprob, mean entropy]  (word = whitespace unit)
  cov: per source char, cumulative cross-attention mass the drafter put on it while producing the
       displayed text (low = probably not translated yet / omitted)
These are inputs of the v2 evidence embedding; at inference they come from the same pass.
  python evidence.py --inp data/nllbwk_raw/windows.jsonl --out data/nllbwk_raw/evidence.jsonl
"""
import argparse, json, os
import torch

DRAFTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ckpt", "nllb_waitk")


class Evidence:
    def __init__(self, path=DRAFTER, device="cuda"):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path, src_lang="zho_Hans", tgt_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float16, attn_implementation="eager").to(device).eval()
        self.dev = device
        self.prefix0 = [self.model.config.decoder_start_token_id, self.tok.convert_tokens_to_ids("eng_Latn")]

    def _enc(self, x):
        src = x["src_prefix"]
        e = self.tok(src, return_offsets_mapping=True, truncation=True, max_length=256)
        shown = (x["committed"] + " " + x["draft"]).strip()
        t = self.tok(text_target=shown, add_special_tokens=False, return_offsets_mapping=True)
        # word index of each target token, relative to the draft words
        nc = len(x["committed"].split())
        starts, pos = [], 0
        for w in shown.split():
            pos = shown.index(w, pos); starts.append(pos); pos += len(w)
        wid = []
        for s, e_ in t.offset_mapping:
            c = s if shown[s:s + 1].strip() else min(e_ - 1, len(shown) - 1)  # skip leading space
            j = max(i for i, st in enumerate(starts) if st <= max(c, 0))
            wid.append(j - nc)
        return e.input_ids, e.offset_mapping, self.prefix0 + t.input_ids, wid, len(src), len(x["draft"].split())

    @torch.no_grad()
    def __call__(self, xs):
        enc = [self._enc(x) for x in xs]
        pad = self.tok.pad_token_id
        S = max(len(e[0]) for e in enc); T = max(len(e[2]) for e in enc)
        src = torch.tensor([e[0] + [pad] * (S - len(e[0])) for e in enc], device=self.dev)
        dec = torch.tensor([e[2] + [pad] * (T - len(e[2])) for e in enc], device=self.dev)
        dam = torch.tensor([[1] * len(e[2]) + [0] * (T - len(e[2])) for e in enc], device=self.dev)
        out = self.model(input_ids=src, attention_mask=src != pad, decoder_input_ids=dec,
                         decoder_attention_mask=dam, output_attentions=True)
        tok_lp, ent = [], []                                         # per row to bound memory (V=256k)
        for b in range(len(enc)):
            lp = out.logits[b].float().log_softmax(-1)               # [T,V]; position t predicts dec[t+1]
            ent.append(-(lp.exp() * lp).sum(-1))
            tok_lp.append(lp[:-1].gather(-1, dec[b, 1:, None])[:, 0])  # logprob of dec[t+1]
            del lp
        tok_lp = torch.stack(tok_lp); ent = torch.stack(ent)
        ca = torch.stack(out.cross_attentions).float().mean((0, 2))  # [B,T,S] avg layers, heads
        res = []
        for b, (sids, soff, dids, wid, nsrc, nd) in enumerate(enc):
            n0 = len(self.prefix0)
            ev = [[0.0, 0.0, 0.0, 0] for _ in range(nd)]             # sum lp, min lp, sum ent, count
            for k, w in enumerate(wid):
                if 0 <= w < nd:
                    l = tok_lp[b, n0 - 1 + k].item(); h = ent[b, n0 - 1 + k].item()
                    e_ = ev[w]
                    e_[1] = min(e_[1], l) if e_[3] else l
                    e_[0] += l; e_[2] += h; e_[3] += 1
            ev = [[round(s / max(c, 1), 3), round(m, 3), round(h / max(c, 1), 3)] for s, m, h, c in ev]
            # coverage: attention from the shown text's tokens (decoder inputs after prefix0) to source tokens
            m = ca[b, n0 - 1:len(dids) - 1, :len(sids)].sum(0)     # [S]
            cov = [0.0] * nsrc
            for j, (s, e_) in enumerate(soff):
                if e_ > s:
                    for c in range(s, min(e_, nsrc)):
                        cov[c] = round(m[j].item() / (e_ - s), 3)
            res.append({"ev": ev, "cov": cov})
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    E = Evidence()
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(done, len(data), a.bs):
            b = data[i:i + a.bs]
            for x, r in zip(b, E(b)):
                f.write(json.dumps({"key": x["key"], "step": x["step"], **r}) + "\n")
            if (i - done) % (a.bs * 100) == 0:
                print(i, flush=True)
    print("EV_DONE", flush=True)


if __name__ == "__main__":
    main()
