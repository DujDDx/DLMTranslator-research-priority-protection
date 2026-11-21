#!/usr/bin/env python3
"""Reviser v2: streaming-aware edit diffusion on top of the v1 detect-then-infill DLM (dream_edit.py).

All v1 weights (backbone + LoRA + detect head) are kept and used as initialisation; every new
module is zero-/near-zero-initialised so that v2 == v1 at step 0. Components (toggle with --use):
  ev     drafter-evidence embedding: per draft word [rescored logprob mean/min, entropy, age, staleness,
         source-complete] -> MLP -> added to the word's token embeddings (zero-init output layer)
  cov    source-coverage embedding: drafter cross-attention mass per source char -> MLP -> added to the
         prompt's source tokens (zero-init); low coverage = probably untranslated / omitted
  anchor draft-anchored soft mask: an edit slot's input = (1-l)*e[MASK] + l*e[original draft token],
         l = sigmoid(gate([word evidence, p_detect])) learned (init ~0.05)
  sm     soft-masked refinement (SM-DLM): still-masked slots at step>=1 mix e[MASK] with the
         previous step's top-k prediction embeddings (learned scalar weight)
  len    coverage-conditioned length head: predicts #new tokens (0..16) for each change span /
         insertion point from its hidden state + source uncovered-mass; replaces fixed G/I slots
  sc     flicker-aware self-correction: the detect head re-reads ONLY freshly filled slots, remasks
         doubtful ones and refills (<= R rounds); trained on-policy on the model's own fills
  fpw    flicker-weighted detection loss: false positives on long-displayed words weigh more

  python dream_edit2.py join --labels ../labels/nllbwk_qw38/train --evidence data/nllbwk_raw/evidence.jsonl --out data/v2
  DLM=sdar4 python dream_edit2.py train --data data/v2 --init ../ckpt/edit_sdar4/final --out ../ckpt/v2_sdar4_full
  DLM=sdar4 python dream_edit2.py predict --ckpt ../ckpt/v2_sdar4_full/final --inp data/v2/dev.jsonl --out ../preds/v2.dev.jsonl
"""
import argparse, glob, json, math, os, random, time

import torch
import torch.nn as nn
import torch.nn.functional as F

import dream_edit as v1
from dream_edit import DLM, MASK, NULL, Words, word_edits, pad_batch, prompt

NF = 6          # word evidence features
LMAX = 16       # length head classes 0..LMAX
K = 3           # soft-mask top-k
ALL = ("ev", "cov", "anchor", "sm", "len", "sc", "fpw")


# ----------------------------------------------------------------------------- features
def wfeat(x, n):
    ev = x.get("ev") or []
    ev = ev + [[0.0, 0.0, 0.0]] * (n - len(ev))
    age = (x.get("age") or []) + [0] * n
    st = (x.get("stale") or []) + [0] * n
    c = float(x.get("complete", x.get("src_frac", 0) >= 1))
    f = lambda v: max(-10.0, min(0.0, v)) / 5
    return [[f(ev[i][0]), f(ev[i][1]), min(ev[i][2], 6.0) / 3, math.log1p(age[i]) / 2,
             math.log1p(st[i]) / 3, c] for i in range(n)]


def prompt_feats(tok, x):
    """prompt ids, per-token source-coverage feature (or None), global uncovered fraction."""
    ps = prompt(tok, x)
    ids = tok(ps, add_special_tokens=False).input_ids
    src, cov = x["src_prefix"], x.get("cov") or []
    s0 = ps.index("Chinese so far: ") + len("Chinese so far: ")
    cf = []
    for a_, b_ in char_offsets(tok, ps, ids):
        lo, hi = max(a_, s0) - s0, min(b_, s0 + len(src)) - s0
        cf.append([min(sum(cov[lo:hi]) / (hi - lo), 2.0), 1.0] if (hi > lo and len(cov) >= hi) else None)
    unc = sum(c < 0.1 for c in cov) / len(cov) if cov else 0.0
    return ids, cf, unc


def char_offsets(tok, text, ids):
    """(start, end) char offsets per token for byte-level BPE tokenizers (slow tokenizers have no offsets)."""
    if not hasattr(char_offsets, "c"):
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        char_offsets.c = ({v: k for k, v in bytes_to_unicode().items()}, set(tok.get_added_vocab()))
    bd, added = char_offsets.c
    cob = []
    for ci, ch in enumerate(text):
        cob += [ci] * len(ch.encode())
    cob.append(len(text))
    out, b = [], 0
    for t in tok.convert_ids_to_tokens(ids):
        n = len(t.encode()) if t in added else len(bytes(bd[c] for c in t))
        out.append((cob[b], cob[min(b + n, len(cob) - 1)] if b + n < len(cob) else len(text))); b += n
    assert b == len(cob) - 1, "offset mismatch"
    return out


def canvas2(W, edits, nslot):
    """edits: [(kind 'chg'|'ins', i1, i2, new_ids|None)], nslot[k] slots for edit k.
    Returns canvas ids, word index per canvas pos (-1 for slots), slots[k] = dict(pos, tgt, anc, aw)."""
    chg = {e[1]: k for k, e in enumerate(edits) if e[0] == "chg"}
    ins = {e[1]: k for k, e in enumerate(edits) if e[0] == "ins"}
    canvas, cw, slots = [], [], [None] * len(edits)

    def put(k, anc_toks, anc_words):
        e, n = edits[k], nslot[k]
        pos = list(range(len(canvas), len(canvas) + n))
        canvas.extend([MASK] * n); cw.extend([-1] * n)
        tgt = None
        if e[3] is not None:
            if len(e[3]) > n:
                return False
            tgt = e[3] + [NULL] * (n - len(e[3]))
        slots[k] = dict(pos=pos, tgt=tgt, anc=[anc_toks[j] if j < len(anc_toks) else -1 for j in range(n)],
                        aw=[anc_words[j] if j < len(anc_words) else -1 for j in range(n)])
        return True

    if -1 in ins and not put(ins[-1], [], []):
        return None
    i, n = 0, len(W.words)
    while i < n:
        if i in chg:
            e = edits[chg[i]]
            toks = [t for j in range(e[1], e[2]) for t in W.tok_of[j]]
            ws = [j for j in range(e[1], e[2]) for _ in W.tok_of[j]]
            if not put(chg[i], toks, ws):
                return None
            last, i = e[2] - 1, e[2]
        else:
            canvas.extend(W.tok_of[i]); cw.extend([i] * len(W.tok_of[i])); last, i = i, i + 1
        if last in ins and not put(ins[last], [], []):
            return None
    if any(s is None for s in slots):  # an edit could not be placed (e.g. insertion inside a span)
        return None
    return canvas, cw, slots


def edit_pool(e, W, h, unc):
    """length-head input for one edit: pooled hidden over the draft tokens it touches + 4 scalars."""
    starts = [sum(len(t) for t in W.tok_of[:j]) for j in range(len(W.words) + 1)]
    if e[0] == "chg":
        v = h[starts[e[1]]:starts[e[2]]].mean(0); nt = starts[e[2]] - starts[e[1]]
    else:
        v = h[starts[e[1] + 1] - 1] if e[1] >= 0 else h[0]; nt = 0
    s = torch.tensor([float(e[0] == "chg"), float(e[0] == "ins"), nt / 8, unc], device=h.device, dtype=v.dtype)
    return torch.cat([v, s])


# ----------------------------------------------------------------------------- model
class V2(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.ev = nn.Sequential(nn.Linear(NF, 128), nn.GELU(), nn.Linear(128, H))
        self.cov = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, H))
        self.gate = nn.Linear(NF + 1, 1)
        self.sm = nn.Parameter(torch.tensor(-3.0))
        self.len = nn.Sequential(nn.Linear(H + 4, 256), nn.GELU(), nn.Linear(256, LMAX + 1))
        for m in (self.ev[-1], self.cov[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, -3.0)

    def inject(self, emb, Fd, E):
        dt = emb.dtype
        e = emb.float()
        if "wf" in Fd:
            e = e + Fd["wm"][..., None] * self.ev(Fd["wf"])
        if "cf" in Fd:
            e = e + Fd["cm"][..., None] * self.cov(Fd["cf"])
        if "anc" in Fd:
            lam = torch.sigmoid(self.gate(Fd["gf"]))[..., 0] * (Fd["anc"] >= 0).float()
            e = e * (1 - lam[..., None]) + lam[..., None] * E(Fd["anc"].clamp(min=0)).float()
        if "tk" in Fd:
            lam2 = torch.sigmoid(self.sm) * Fd["smm"]
            mix = (Fd["tp"][..., None] * E(Fd["tk"]).float()).sum(-2)
            e = e * (1 - lam2[..., None]) + lam2[..., None] * mix
        return e.to(dt)


class M2:
    """v1 EditModel (core + detect head) + V2 modules."""

    def __init__(self, em, v2, use):
        self.em, self.v2, self.use = em, v2, set(use)
        self.E = em.core.model.embed_tokens

    def hidden(self, ids, am, pos, Fd=None):
        emb = self.E(ids)
        if Fd:
            emb = self.v2.inject(emb, Fd, self.E)
        core = self.em.core.model
        if DLM == "dream":
            return core(inputs_embeds=emb, attention_mask=am, position_ids=pos)[0]
        if isinstance(am, str):
            T = ids.shape[1]
            am = torch.ones((1, 1, T, T), dtype=torch.bool, device=ids.device)
            pos = torch.arange(T, device=ids.device)[None]
        return core(inputs_embeds=emb, attention_mask=am, position_ids=pos).last_hidden_state


def collate(rows, dev):
    """rows: dict(ids, wf={pos:vec}, cf={pos:vec}, anc={pos:(id, gf)}, sm={pos:(ids, probs)})."""
    ids, am, pos = pad_batch([r["ids"] for r in rows], dev)
    B, T = ids.shape
    Fd = {}
    if any(r.get("wf") for r in rows):
        wf, wm = torch.zeros(B, T, NF), torch.zeros(B, T)
        for b, r in enumerate(rows):
            for q, v in (r.get("wf") or {}).items():
                wf[b, q] = torch.tensor(v); wm[b, q] = 1
        Fd["wf"], Fd["wm"] = wf.to(dev), wm.to(dev)
    if any(r.get("cf") for r in rows):
        cf, cm = torch.zeros(B, T, 2), torch.zeros(B, T)
        for b, r in enumerate(rows):
            for q, v in (r.get("cf") or {}).items():
                cf[b, q] = torch.tensor(v); cm[b, q] = 1
        Fd["cf"], Fd["cm"] = cf.to(dev), cm.to(dev)
    if any(r.get("anc") for r in rows):
        anc, gf = torch.full((B, T), -1, dtype=torch.long), torch.zeros(B, T, NF + 1)
        for b, r in enumerate(rows):
            for q, (a_, g) in (r.get("anc") or {}).items():
                anc[b, q] = a_; gf[b, q] = torch.tensor(g)
        Fd["anc"], Fd["gf"] = anc.to(dev), gf.to(dev)
    if any(r.get("sm") for r in rows):
        tk, tp, smm = torch.full((B, T, K), MASK, dtype=torch.long), torch.zeros(B, T, K), torch.zeros(B, T)
        for b, r in enumerate(rows):
            for q, (ti, pi) in (r.get("sm") or {}).items():
                tk[b, q] = torch.tensor(ti); tp[b, q] = torch.tensor(pi); smm[b, q] = 1
        Fd["tk"], Fd["tp"], Fd["smm"] = tk.to(dev), tp.to(dev), smm.to(dev)
    return ids, am, pos, Fd


def seq_feats(use, P, cf, tok_word, wf):
    """sparse feature dicts for a sequence = prompt (len P) + tokens whose word index is tok_word[j] (-1 = none)."""
    r = {}
    if "cov" in use:
        r["cf"] = {q: v for q, v in enumerate(cf) if v is not None}
    if "ev" in use:
        r["wf"] = {P + j: wf[w] for j, w in enumerate(tok_word) if w >= 0}
    return r


def load2(ckpt=None, init=None, train=False, max_mem="13GiB", skip0=False, lora_r=32, use=ALL):
    if train:
        tok, model, em = v1.load(max_mem=max_mem, train=True, lora_r=lora_r)
        if init:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(os.path.join(init, "adapter_model.safetensors")))
            em.head.load_state_dict(torch.load(os.path.join(init, "head.pt"), map_location=em.head.weight.device, weights_only=True))
    else:
        tok, model, em = v1.load(ckpt, max_mem=max_mem, skip0=skip0)
        use = json.load(open(os.path.join(ckpt, "v2cfg.json")))["use"]
    v2 = V2(em.core.config.hidden_size)
    src = ckpt if not train else (init if init and os.path.exists(os.path.join(init, "v2.pt")) else None)
    if src:
        v2.load_state_dict(torch.load(os.path.join(src, "v2.pt"), map_location="cpu", weights_only=True))
    v2.to(em.core.model.embed_tokens.weight.device).float()
    v2.len.to(em.head.weight.device)
    return tok, model, M2(em, v2, use)


def save2(model, m2, d, a):
    model.save_pretrained(d)
    torch.save(m2.em.head.state_dict(), os.path.join(d, "head.pt"))
    torch.save(m2.v2.state_dict(), os.path.join(d, "v2.pt"))
    json.dump({"use": sorted(m2.use), "args": vars(a)}, open(os.path.join(d, "v2cfg.json"), "w"))


# ----------------------------------------------------------------------------- training data
def make_example(tok, x, a, use, rng):
    d, t = x["draft"].split(), x["clean_target"].split()
    if not d:
        return None
    W = Words(tok, d); nd = len(d)
    change, ins_after, ins_before, spans, ins = word_edits(d, t)
    p, cf, unc = prompt_feats(tok, x)
    wf = wfeat(x, nd)
    lab = [[change[w], ins_after[w], ins_before if w == 0 else 0] for w in W.word_of_tok]
    age = (x.get("age") or []) + [0] * nd
    wneg = [1 + (a.fp_age * math.log1p(age[w]) if "fpw" in use else 0) for w in W.word_of_tok]
    neg = []
    if rng.random() < a.p_neg:
        free = [i for i in range(nd) if not change[i]]
        if free:
            i = rng.choice(free); L = rng.randint(1, 3); j = i
            while j < nd and j < i + L and not change[j] and (j == i or not ins_after[j - 1]):
                j += 1
            if not ins_before or i > 0:
                neg.append((i, j, d[i:j]))
    ids_of = lambda ws: [tt for w in ws for tt in tok(" " + w, add_special_tokens=False).input_ids]
    edits = [("chg", i1, i2, ids_of(new)) for i1, i2, new in sorted(spans + neg)]
    edits += [("ins", q, q, ids_of(new)) for q, new in sorted(ins.items())]
    # length-head examples: all edits + up to 2 random non-insertion gaps (target 0)
    lenx = [(e, len(e[3])) for e in edits if len(e[3]) <= LMAX]
    if "len" in use:
        gaps = [q for q in range(-1, nd) if q not in ins]
        for q in rng.sample(gaps, min(2, len(gaps))):
            lenx.append((("ins", q, q, []), 0))
    cv = None
    if edits:
        if "len" in use:
            nslot = [len(e[3]) + rng.choice((0, 0, 0, 1, 1, 2)) for e in edits]
            nslot = [max(n, 1) for n in nslot]
        else:
            nslot = [sum(len(W.tok_of[j]) for j in range(e[1], e[2])) + a.G if e[0] == "chg" else a.I for e in edits]
            if getattr(a, "nodrop", False):  # keep long rewrites (v1 dropped the whole example -> NULL-heavy, shrinking prior)
                nslot = [max(n, len(e[3])) for n, e in zip(nslot, edits)]
        cv = canvas2(W, edits, nslot)
        if cv is None:
            return None
    return dict(p=p, cf=cf, unc=unc, W=W, wf=wf, draft=W.ids, lab=lab, wneg=wneg, lenx=lenx, cv=cv)


def canvas_row(e, use, pdet=None, sm=None, commit=None):
    """features for prompt+canvas. pdet: per-word detect prob (for anchor gate); sm: {canvas pos: (ids, probs)};
    commit: {canvas pos: token id} slots replaced by the model's own fill (no anchor/sm there)."""
    canvas, cw, slots = e["cv"]
    P = len(e["p"])
    ids = e["p"] + list(canvas)
    for q, tkn in (commit or {}).items():
        ids[P + q] = tkn
    r = dict(ids=ids, **seq_feats(use, P, e["cf"], cw, e["wf"]))
    if "anchor" in use:
        r["anc"] = {}
        for s in slots:
            for q, a_, w in zip(s["pos"], s["anc"], s["aw"]):
                if a_ >= 0 and q not in (commit or {}):
                    r["anc"][P + q] = (a_, e["wf"][w] + [pdet[w] if pdet is not None else 0.5])
    if sm:
        r["sm"] = {P + q: v for q, v in sm.items() if q not in (commit or {})}
    return r


# ----------------------------------------------------------------------------- train
def train(a):
    use = set(ALL) if a.use == "all" else set() if a.use == "none" else set(a.use.split(","))
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    tok, model, m2 = load2(init=a.init, train=True, max_mem=a.max_mem, lora_r=a.lora, use=use)
    em = m2.em
    rows = [json.loads(l) for l in open(os.path.join(a.data, "train.jsonl"), encoding="utf-8")]
    rng.shuffle(rows)
    rows = rows[: a.limit or None]
    data = []
    for x in rows:
        e = make_example(tok, x, a, use, rng)
        if e and len(e["p"]) + len(e["draft"]) + 2 * LMAX + 8 <= a.max_len:
            data.append(e)
    print(f"{len(data)}/{len(rows)} usable; with infill {sum(e['cv'] is not None for e in data)}; use={sorted(use)}", flush=True)
    dev0 = m2.E.weight.device; hdev = em.head.weight.device
    lora = [p for p in model.parameters() if p.requires_grad]
    new = list(m2.v2.parameters())
    params = lora + list(em.head.parameters()) + new
    opt = torch.optim.AdamW([{"params": lora + list(em.head.parameters()), "lr": a.lr},
                             {"params": new, "lr": a.lr_new}], weight_decay=0.0)
    steps = max(1, len(data) // (a.bs * a.accum) * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.05, 1 - s / steps))
    scaler = torch.amp.GradScaler()
    posw = torch.tensor([a.pos_weight] * 3, device=hdev)
    os.makedirs(a.out, exist_ok=True)
    step, t0, ema, skipped, did = 0, time.time(), None, 0, False
    acc = {k: 0.0 for k in ("det", "len", "fill", "plan")}
    model.train()
    for ep in range(a.epochs):
        order = sorted(range(len(data)), key=lambda i: len(data[i]["p"]) + len(data[i]["draft"]) + rng.random() * 30)
        batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
        rng.shuffle(batches)
        for bi, b in enumerate(batches):
            ex = [data[i] for i in b]
            # ---- detect (+ length head on the same hidden states)
            drows = []
            for e in ex:
                r = dict(ids=e["p"] + e["draft"], **seq_feats(use, len(e["p"]), e["cf"], e["W"].word_of_tok, e["wf"]))
                drows.append(r)
            ids, am, pos, Fd = collate(drows, dev0)
            with torch.autocast("cuda", dtype=torch.float16):
                h = m2.hidden(ids, am, pos, Fd)
            hs, ls, ws, pdets, lfe, lt = [], [], [], [], [], []
            for r, e in enumerate(ex):
                P = len(e["p"]); hd = h[r, P:P + len(e["draft"])]
                hs.append(hd); ls.extend(e["lab"]); ws.extend(e["wneg"])
                if "len" in use:
                    for ed, n in e["lenx"]:
                        lfe.append(edit_pool(ed, e["W"], hd, e["unc"])); lt.append(n)
            z = em.head(torch.cat(hs).float())
            lab = torch.tensor(ls, dtype=torch.float, device=hdev)
            wt = torch.where(lab > 0.5, torch.ones_like(lab), torch.tensor(ws, device=hdev)[:, None].expand_as(lab))
            ld = (F.binary_cross_entropy_with_logits(z, lab, pos_weight=posw, reduction="none") * wt).mean()
            with torch.no_grad():  # per-word detect prob for the anchor gate
                pz = torch.sigmoid(z[:, 0]).cpu(); k0 = 0
                for e in ex:
                    pw = [0.0] * len(e["W"].words)
                    for j, w in enumerate(e["W"].word_of_tok):
                        pw[w] = max(pw[w], pz[k0 + j].item())
                    k0 += len(e["draft"]); pdets.append(pw)
            ll = torch.zeros((), device=hdev)
            if lfe:
                ll = F.cross_entropy(m2.v2.len(torch.stack(lfe).float().to(hdev)), torch.tensor(lt, device=hdev))
            # ---- infill: single pass, or (sm/sc) two-pass on-policy refinement
            fx = [(e, pw) for e, pw in zip(ex, pdets) if e["cv"] is not None]
            lf = torch.zeros((), device=hdev); lp = torch.zeros((), device=hdev)
            if fx:
                two = ("sm" in use or "sc" in use) and rng.random() < a.p_two
                commits, sms = [None] * len(fx), [None] * len(fx)
                if two:
                    crow = [canvas_row(e, use, pw) for e, pw in fx]
                    ids, am, pos, Fd = collate(crow, dev0)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        h1 = m2.hidden(ids, am, pos, Fd)
                    for r, (e, pw) in enumerate(fx):
                        P = len(e["p"]); qs = [q for s in e["cv"][2] for q in s["pos"]]
                        lg = em.core.lm_head(h1[r, [P + q - 1 for q in qs]]).float().softmax(-1)
                        tp, ti = lg.topk(K, -1)
                        commits[r] = {q: ti[j, 0].item() for j, q in enumerate(qs) if rng.random() < 0.5}
                        if "sm" in use:
                            sms[r] = {q: (ti[j].tolist(), tp[j].tolist()) for j, q in enumerate(qs)}
                if not two and a.p_reveal > 0:
                    # slot-prefix reveal: teacher-force a random-length prefix of each slot's content so the
                    # fill head learns p(next slot token | src, context, slot prefix) -- exactly the
                    # conditional queried by left-to-right structured slot decoding (dec=slot/slotdd)
                    for r, (e, pw) in enumerate(fx):
                        if rng.random() < a.p_reveal:
                            cm = {}
                            for sl in e["cv"][2]:
                                if sl["tgt"] is None:
                                    continue
                                nc = sum(t != NULL for t in sl["tgt"])
                                L = rng.randint(0, min(nc, len(sl["pos"]) - 1))
                                cm.update(dict(zip(sl["pos"][:L], sl["tgt"][:L])))
                            commits[r] = cm
                crow = [canvas_row(e, use, pw, sms[r], commits[r]) for r, (e, pw) in enumerate(fx)]
                ids, am, pos, Fd = collate(crow, dev0)
                with torch.autocast("cuda", dtype=torch.float16):
                    h2 = m2.hidden(ids, am, pos, Fd)
                hf, tf, hc, yc = [], [], [], []
                for r, (e, pw) in enumerate(fx):
                    P = len(e["p"]); cm = commits[r] or {}
                    for s in e["cv"][2]:
                        for q, tt in zip(s["pos"], s["tgt"]):
                            if q in cm:
                                hc.append(h2[r, P + q]); yc.append(float(cm[q] != tt))
                            else:
                                hf.append(h2[r, P + q - 1]); tf.append(tt)
                if hf:
                    tft = torch.tensor(tf, device=hdev)
                    wl = torch.where(tft == NULL, a.w_null, 1.0)
                    lf = ((F.cross_entropy(em.core.lm_head(torch.stack(hf)).float(), tft, reduction="none") * wl).sum() / wl.sum()).to(hdev)
                if hc and "sc" in use:
                    zc = em.head(torch.stack(hc).float().to(hdev))[:, 0]
                    lp = F.binary_cross_entropy_with_logits(zc, torch.tensor(yc, device=hdev), pos_weight=posw[0])
            loss = ld + a.w_len * ll + a.w_fill * lf + a.w_plan * lp
            lv = loss.item()
            if not math.isfinite(lv) or (ema is not None and step > 200 and lv > a.spike * ema):
                skipped += 1
            else:
                ema = lv if ema is None else 0.98 * ema + 0.02 * lv
                scaler.scale(loss / a.accum).backward(); did = True
                for k, v in (("det", ld), ("len", ll), ("fill", lf), ("plan", lp)):
                    acc[k] += v.item()
            if (bi + 1) % a.accum == 0:
                if did:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, a.clip)
                    scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True); sched.step(); did = False; step += 1
                if step % 20 == 0:
                    n = 20 * a.accum
                    print(f"ep {ep} step {step}/{steps} " + " ".join(f"{k} {v / n:.4f}" for k, v in acc.items())
                          + f" gate {torch.sigmoid(m2.v2.gate.bias).item():.3f} sm {torch.sigmoid(m2.v2.sm).item():.3f}"
                          f" skipped {skipped} {time.time() - t0:.0f}s", flush=True)
                    acc = {k: 0.0 for k in acc}
                if step % a.save_every == 0:
                    save2(model, m2, os.path.join(a.out, f"step{step}"), a)
                if a.max_steps and step >= a.max_steps:
                    break
        if a.max_steps and step >= a.max_steps:
            break
    save2(model, m2, os.path.join(a.out, "final"), a)
    print("TRAIN_DONE", flush=True)


# ----------------------------------------------------------------------------- inference
class Reviser2:
    def __init__(self, ckpt, th=0.4, th_ins=None, S=2, margin=1, R=2, th_sc=0.5, G=3, I=6, skip0=True, null_bias=0.0, dec="topk", tau=0.9, nocjk=False):
        self.dec, self.tau = dec, tau
        self.ban = None
        self.nb = math.exp(-null_bias)  # NULL prob multiplier at infill (counters the NULL-heavy slot prior)
        self.tok, self.model, self.m2 = load2(ckpt, skip0=skip0)
        self.model.eval()
        if nocjk:  # target-language constraint: never infill tokens containing CJK characters (zh->en)
            import re
            cj = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")
            self.ban = torch.tensor([i for i in range(len(self.tok)) if cj.search(self.tok.decode([i]))], dtype=torch.long)
        self.use = self.m2.use
        self.dev = self.m2.E.weight.device
        self.th, self.th_ins = th, th_ins if th_ins is not None else th
        self.S, self.margin, self.R, self.th_sc, self.G, self.I = S, margin, R, th_sc, G, I

    def _slot_decode(self, e, use, pdet, slots, fill, dist, nfe):
        """Structured slot decoding (training-free). Slot targets are left-aligned (content then NULL
        padding), so each slot is decoded from a left-to-right frontier: every step commits the
        frontier token of every open slot, plus following tokens of that slot while their confidence
        >= tau (Fast-dLLM-style confident parallel commits, but never across an uncertain token, so two
        adjacent positions are only committed together when both are near-deterministic). A committed
        NULL closes the slot (rest = NULL). 'dedup' additionally refuses a top-1 equal to the token just
        committed to its left (falls back to top-2) -- the dominant failure of independent parallel fill.
        dec: 'slot' | 'slotdd' (slot + dedup) | 'conf' (unstructured Fast-dLLM threshold)."""
        P = len(e["p"]); tau = self.tau; dd = self.dec == "slotdd"
        fr = [0] * len(slots)
        open_ = [k for k, s in enumerate(slots) if s["pos"]]
        while open_:
            todo = [q for k in open_ for q in slots[k]["pos"][fr[k]:]]
            row = canvas_row(e, use, pdet, {q: dist[q] for q in todo if q in dist} if "sm" in use else None, fill)
            hh = self._h(row); nfe += 1
            lg = self.m2.em.core.lm_head(hh[[P + q - 1 for q in todo]]).float().softmax(-1)
            lg[:, NULL] *= self.nb
            if self.ban is not None:
                lg[:, self.ban.to(lg.device)] = 0
            tp, ti = lg.topk(K, -1)
            got = {q: (ti[j].tolist(), tp[j].tolist()) for j, q in enumerate(todo)}
            dist.update(got)
            if self.dec == "conf":
                best = max(todo, key=lambda q: got[q][1][0])
                for q in todo:
                    if q == best or got[q][1][0] >= tau:
                        fill[q] = got[q][0][0]
                open_ = [k for k in open_ if any(q not in fill for q in slots[k]["pos"])]
                for k in open_:
                    fr[k] = 0
                    slots[k]["pos"] = [q for q in slots[k]["pos"] if q not in fill]
                continue
            nxt = []
            for k in open_:
                pos = slots[k]["pos"]; j = fr[k]; first = True
                while j < len(pos):
                    ids, ps = got[pos[j]]
                    t, p = ids[0], ps[0]
                    if dd and j > 0 and t != NULL and t == fill.get(pos[j - 1]) and len(ids) > 1:
                        t, p = ids[1], ps[1]
                    if not first and p < tau:
                        break
                    fill[pos[j]] = t; j += 1; first = False
                    if t == NULL:
                        for q in pos[j:]:
                            fill[q] = NULL
                        j = len(pos)
                fr[k] = j
                if j < len(pos):
                    nxt.append(k)
            open_ = nxt
        return nfe

    def _h(self, row):
        ids, am, pos, Fd = collate([row], self.dev)
        return self.m2.hidden(ids, "full", None, Fd)[0]

    @torch.no_grad()
    def __call__(self, x):
        d = x["draft"].split()
        if not d:
            return x["draft"], 1
        tok, use, em = self.tok, self.use, self.m2.em
        W = Words(tok, d); nd = len(d)
        p, cf, unc = prompt_feats(tok, x); P = len(p)
        wf = wfeat(x, nd)
        h = self._h(dict(ids=p + W.ids, **seq_feats(use, P, cf, W.word_of_tok, wf)))[P:]
        pr = torch.sigmoid(em.head(h.float())).cpu()
        wp = torch.zeros(nd, 3)
        for k, w in enumerate(W.word_of_tok):
            wp[w] = torch.maximum(wp[w], pr[k])
        edits, i = [], 0
        while i < nd:
            if wp[i, 0] >= self.th:
                j = i
                while j < nd and wp[j, 0] >= self.th:
                    j += 1
                edits.append(("chg", i, j, None)); i = j
            else:
                i += 1
        if wp[0, 2] >= self.th_ins:
            edits.append(("ins", -1, -1, None))
        edits += [("ins", q, q, None) for q in range(nd) if wp[q, 1] >= self.th_ins]
        if not edits:
            return x["draft"], 1
        if "len" in use:
            n = self.m2.v2.len(torch.stack([edit_pool(e, W, h, unc) for e in edits]).float().to(em.head.weight.device)).argmax(-1).tolist()
            keep = [k for k, e in enumerate(edits) if not (e[0] == "ins" and n[k] == 0)]
            edits = [edits[k] for k in keep]; nslot = [max(1, n[k] + self.margin) for k in keep]
            if not edits:
                return x["draft"], 1
        else:
            nslot = [sum(len(W.tok_of[j]) for j in range(e[1], e[2])) + self.G if e[0] == "chg" else self.I for e in edits]
        cv = canvas2(W, edits, nslot)
        if cv is None:
            return x["draft"], 1
        canvas, cw, slots = cv
        e = dict(p=p, cf=cf, wf=wf, cv=cv)
        pdet = wp[:, 0].tolist()
        qs = [q for s in slots for q in s["pos"]]
        fill, dist = {}, {}
        nfe, per = 1, max(1, math.ceil(len(qs) / self.S))
        todo = list(qs)
        if self.dec != "topk":
            nfe = self._slot_decode(e, use, pdet, slots, fill, dist, nfe)
            todo = []
        while todo:
            row = canvas_row(e, use, pdet, {q: dist[q] for q in todo if q in dist} if "sm" in use else None, fill)
            hh = self._h(row)
            lg = em.core.lm_head(hh[[P + q - 1 for q in todo]]).float().softmax(-1)
            lg[:, NULL] *= self.nb
            tp, ti = lg.topk(K, -1); nfe += 1
            for j, q in enumerate(todo):
                dist[q] = (ti[j].tolist(), tp[j].tolist())
            for j in tp[:, 0].argsort(descending=True)[:per].tolist():
                fill[todo[j]] = ti[j, 0].item()
            todo = [q for q in todo if q not in fill]
        if "sc" in use:
            for _ in range(self.R):
                hh = self._h(canvas_row(e, use, pdet, None, fill)); nfe += 1
                pc = torch.sigmoid(em.head(hh[[P + q for q in qs]].float())[:, 0]).tolist()
                bad = [q for q, v in zip(qs, pc) if v >= self.th_sc]
                if not bad:
                    break
                keep = {q: t for q, t in fill.items() if q not in bad}
                hh = self._h(canvas_row(e, use, pdet, {q: dist[q] for q in bad} if "sm" in use else None, keep)); nfe += 1
                lg = em.core.lm_head(hh[[P + q - 1 for q in bad]]).float().softmax(-1)
                lg[:, NULL] *= self.nb
                tp, ti = lg.topk(K, -1)
                for j, q in enumerate(bad):
                    fill[q] = ti[j, 0].item(); dist[q] = (ti[j].tolist(), tp[j].tolist())
        out = [fill.get(q, t) for q, t in enumerate(canvas)]
        out = [t for t in out if t not in (NULL, MASK)]
        pred = " ".join(tok.decode(out, skip_special_tokens=True).split())
        return (pred if pred else x["draft"]), nfe


def predict(a):
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    r = Reviser2(a.ckpt, a.th, a.th_ins, a.S, a.margin, a.R, a.th_sc, skip0=False, null_bias=a.null_bias)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    em_n = ch = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i, x in enumerate(data):
            torch.cuda.synchronize(); t0 = time.time()
            pred, nfe = r(x)
            torch.cuda.synchronize()
            f.write(json.dumps({**x, "pred": pred, "nfe": nfe, "sec": time.time() - t0}, ensure_ascii=False) + "\n")
            em_n += pred == " ".join(x.get("clean_target", "").split()); ch += pred != x["draft"]
            if i < 5 or i % 200 == 0:
                print(i, nfe, f"{time.time() - t0:.2f}s |", x["draft"], "=>", pred, flush=True)
    print(f"EM {em_n / len(data):.3f} changed {ch / len(data):.3f} n {len(data)}", flush=True)


def join(a):
    ev = {}
    for l in open(a.evidence, encoding="utf-8"):
        r = json.loads(l); ev[(r["key"], r["step"])] = r
    rows = []
    for p in sorted(glob.glob(os.path.join(a.labels, "chunk*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            x = json.loads(l)
            if not x["clean_target"]:
                continue
            r = ev.get((x["key"], x["step"]))
            if r:
                x["ev"], x["cov"] = r["ev"], r["cov"]
            x["type"] = "fix" if x["changed"] else "keep"
            rows.append(x)
    os.makedirs(a.out, exist_ok=True)
    dev, tr = rows[: a.n_dev], rows[a.n_dev:]
    for n, rs in (("dev", dev), ("train", tr)):
        with open(os.path.join(a.out, f"{n}.jsonl"), "w", encoding="utf-8") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"train {len(tr)} dev {len(dev)}; fix rate {sum(x['changed'] for x in rows) / max(1, len(rows)):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    j = sp.add_parser("join")
    j.add_argument("--labels", required=True); j.add_argument("--evidence", required=True)
    j.add_argument("--out", required=True); j.add_argument("--n-dev", type=int, default=1000)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--init", default=None, help="v1 checkpoint dir (LoRA + head.pt) or a v2 checkpoint")
    t.add_argument("--use", default="all", help="comma list of " + ",".join(ALL))
    t.add_argument("--lora", type=int, default=32); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-new", type=float, default=1e-3)
    t.add_argument("--bs", type=int, default=8); t.add_argument("--accum", type=int, default=2)
    t.add_argument("--epochs", type=int, default=1); t.add_argument("--max-len", type=int, default=320)
    t.add_argument("--G", type=int, default=3); t.add_argument("--I", type=int, default=6)
    t.add_argument("--p-neg", type=float, default=0.3); t.add_argument("--pos-weight", type=float, default=3.0)
    t.add_argument("--fp-age", type=float, default=0.5)
    t.add_argument("--p-two", type=float, default=0.5)
    t.add_argument("--p-reveal", type=float, default=0.0, help="prob. of slot-prefix teacher forcing per example")
    t.add_argument("--w-fill", type=float, default=1.0); t.add_argument("--w-len", type=float, default=0.5)
    t.add_argument("--w-plan", type=float, default=0.5)
    t.add_argument("--nodrop", action="store_true", help="enlarge slots to fit long rewrites instead of dropping the example")
    t.add_argument("--w-null", type=float, default=1.0, help="fill-loss weight of NULL targets")
    t.add_argument("--spike", type=float, default=3.0); t.add_argument("--clip", type=float, default=0.5)
    t.add_argument("--limit", type=int, default=0); t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--save-every", type=int, default=1000); t.add_argument("--max-mem", default="13GiB")
    t.add_argument("--seed", type=int, default=0)
    p = sp.add_parser("predict")
    p.add_argument("--ckpt", required=True); p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--th", type=float, default=0.4); p.add_argument("--th-ins", type=float, default=None)
    p.add_argument("--S", type=int, default=2); p.add_argument("--margin", type=int, default=1)
    p.add_argument("--R", type=int, default=2); p.add_argument("--th-sc", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--null-bias", type=float, default=0.0)
    a = ap.parse_args()
    {"join": join, "train": train, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()


class StreamReviser2:
    """stream.py adapter: adds drafter evidence (one teacher-forced NLLB-wk pass) to the window, then revises.
    stream.py supplies age / stale / complete (stream_feats=True)."""
    stream_feats = True

    def __init__(self, ckpt, th=0.4, S=2, R=2, drafter=None, null_bias=0.0, dec="topk", tau=0.9, gate=None, gate_mode="mean", nocjk=False, skip=None):
        self.skip, self.n_skip, self.n_call, self.minev = skip, 0, 0, []
        self.r = Reviser2(ckpt, th, S=S, R=R, null_bias=null_bias, dec=dec, tau=tau, nocjk=nocjk)
        self.gate, self.gate_mode, self.n_rej = gate, gate_mode, 0
        cfg = self.r.use
        self.ev = None
        if "ev" in cfg or "cov" in cfg:
            from evidence import Evidence, DRAFTER
            self.ev = Evidence(drafter or DRAFTER)

    def __call__(self, x):
        if self.ev is not None and x["draft"]:
            x = {**x, **self.ev([x])[0]}
        self.n_call += 1
        if x.get("ev"):
            self.minev.append(min(w[1] for w in x["ev"]))
        if self.skip is not None and x.get("ev") and min(w[1] for w in x["ev"]) > self.skip:
            # evidence-gated revision: the AR drafter, re-scoring the window under the longer source prefix,
            # is confident about every word -> the DLM detector is not invoked (saves its forward pass)
            self.n_skip += 1
            return x["draft"], 0
        pred, nfe = self.r(x)
        if self.gate is not None and pred != x["draft"] and pred.strip():
            # drafter-verified acceptance: the AR drafter re-scores old vs revised window under the same
            # source prefix; a revision whose word-level drafter likelihood collapses (degenerate parallel
            # fill: repeats, sub-word fragments, untranslated spans) is rejected and the window kept.
            y = {**x, "draft": pred}
            o, n = self.ev([x, y])
            def sc(ev):
                if self.gate_mode == "min":
                    return min(w[1] for w in ev)
                return sum(w[0] for w in ev) / max(1, len(ev))
            if sc(n["ev"]) < sc(o["ev"]) - self.gate:
                self.n_rej += 1
                return x["draft"], nfe
        return pred, nfe
