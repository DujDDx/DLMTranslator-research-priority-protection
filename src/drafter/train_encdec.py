"""Wait-k (prefix-to-prefix) fine-tuning of an encoder-decoder MT model (opus-mt / NLLB) as drafter.
Uses the same KD prefix data as the decoder-only drafter (data/train_kd.jsonl):
  encoder <- source prefix ; decoder <- [start(+eng_Latn)] + shown prefix (forced, no loss) + segment (loss)
  + EOS (loss) only when the source is complete, so the model learns NOT to close a sentence on a prefix.
The decoder layout matches EncDecDrafter.extend in stream.py exactly."""
import argparse, json, math, os, random, time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train_kd.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    nllb = "nllb" in a.model.lower()
    tok = AutoTokenizer.from_pretrained(a.model, **(dict(src_lang="zho_Hans", tgt_lang="eng_Latn") if nllb else {}))
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32).cuda().train()
    prefix0 = [model.config.decoder_start_token_id] + ([tok.convert_tokens_to_ids("eng_Latn")] if nllb else [])
    eos = tok.eos_token_id

    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]

    def encode(x):
        pre = x["prefix"].strip(); seg = x["segment"].strip()
        p_ids = tok(text_target=pre, add_special_tokens=False).input_ids if pre else []
        full = tok(text_target=(pre + " " + seg).strip(), add_special_tokens=False).input_ids
        n_fixed = len(p_ids) if full[:len(p_ids)] == p_ids else len(p_ids) - 1  # tokenization may merge at boundary
        seq = prefix0 + full + ([eos] if x["complete"] else [])
        lab = [-100] * (len(prefix0) + max(0, n_fixed)) + seq[len(prefix0) + max(0, n_fixed):]
        return tok(x["src"], truncation=True, max_length=256).input_ids, seq[:-1], lab[1:]

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(data) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * max(0.0, 1 - s / steps))
    scaler = torch.cuda.amp.GradScaler()
    pad = tok.pad_token_id
    step, t0, run = 0, time.time(), 0.0
    for ep in range(a.epochs):
        random.shuffle(data)
        for b in range(0, len(data), a.bs):
            ex = [encode(x) for x in data[b:b + a.bs]]
            ex = [e for e in ex if any(l != -100 for l in e[2])]
            if not ex:
                continue
            S = max(len(e[0]) for e in ex); T = min(256, max(len(e[1]) for e in ex))
            src = torch.tensor([e[0] + [pad] * (S - len(e[0])) for e in ex]).cuda()
            dec = torch.tensor([(e[1] + [pad] * T)[:T] for e in ex]).cuda()
            lab = torch.tensor([(e[2] + [-100] * T)[:T] for e in ex]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=src, attention_mask=(src != pad), decoder_input_ids=dec, labels=lab).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{steps} loss {run:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.half().save_pretrained(a.out, safe_serialization=True); tok.save_pretrained(a.out)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
