#!/usr/bin/env python3
"""Teacher translations for sequence-level KD of the drafter (zh -> en, full sentences).

Input: one zh sentence per line (or a jsonl with "zh"). Output: <outdir>/chunkNNNN.jsonl with {zh, en};
chunked + resumable. --ref <jsonl with zh,en> additionally prints BLEU (for sanity-checking the teacher).
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS = "You are a professional translator. Translate the Chinese text into fluent, faithful English. Output only the translation."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-mem", default="13GiB")
    a = ap.parse_args()
    if a.inp.endswith(".jsonl"):
        srcs = [json.loads(l)["zh"] for l in open(a.inp, encoding="utf-8")]
    else:
        srcs = [l.strip() for l in open(a.inp, encoding="utf-8") if l.strip()]
    os.makedirs(a.outdir, exist_ok=True)
    chunks = [(i, srcs[s:s + a.chunk]) for i, s in enumerate(range(0, len(srcs), a.chunk))]
    todo = [(i, c) for i, c in chunks if not os.path.exists(os.path.join(a.outdir, f"chunk{i:04d}.jsonl"))]
    print(f"{len(srcs)} sentences, {len(chunks)} chunks, {len(todo)} to do", flush=True)
    if todo:
        tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
        n_gpu = torch.cuda.device_count()
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="auto",
                                                     max_memory={i: a.max_mem for i in range(n_gpu)}).eval()
    for ci, chunk in todo:
        t0 = time.time()
        order = sorted(range(len(chunk)), key=lambda j: len(chunk[j]))
        outs = [None] * len(chunk)
        for b in range(0, len(order), a.bs):
            idx = order[b:b + a.bs]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": chunk[j]}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False) for j in idx]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            mx = int(max(len(chunk[j]) for j in idx) * 2.0) + 16
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=mx, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for j, x in zip(idx, g[:, enc.input_ids.shape[1]:]):
                t = tok.decode(x, skip_special_tokens=True).strip()
                outs[j] = " ".join(t.replace("<think>", "").replace("</think>", "").split())
        path = os.path.join(a.outdir, f"chunk{ci:04d}.jsonl")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for zh, en in zip(chunk, outs):
                f.write(json.dumps({"zh": zh, "en": en}, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        print(f"chunk {ci} done: {len(chunk)} in {time.time() - t0:.0f}s", flush=True)
    if a.inp.endswith(".jsonl"):
        import glob, sacrebleu
        ref = [json.loads(l)["en"] for l in open(a.inp, encoding="utf-8")]
        hyp = [json.loads(l)["en"] for f in sorted(glob.glob(os.path.join(a.outdir, "chunk*.jsonl"))) for l in open(f)]
        print(f"BLEU {sacrebleu.corpus_bleu(hyp, [ref]).score:.2f}", flush=True)
    print("KD done", flush=True)


if __name__ == "__main__":
    main()
