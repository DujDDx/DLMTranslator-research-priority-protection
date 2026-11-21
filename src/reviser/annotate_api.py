#!/usr/bin/env python3
"""annotate.py via an OpenAI-compatible llama-server (e.g. ~/llama.cpp/qw38run.sh, Qwen3.8-27B on :8818).
Same prompt / cleaning / chunked resumable output as annotate.py; requests are sent concurrently.
  python annotate_api.py --inp data/nllbwk_raw/windows.jsonl --outdir ../labels/nllbwk_qw38/train --par 8
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import requests
from annotate import SYSTEM, USER, clean, strip_tail_extension


def ask(url, x, think):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(src=x["src_prefix"], committed=x["committed"] or "(nothing yet)",
                                                    draft=x["draft"])}]
    body = {"messages": msgs, "temperature": 0.0, "max_tokens": 4 * len(x["draft"].split()) + 48,
            "chat_template_kwargs": {"enable_thinking": think}}
    for t in range(5):
        try:
            r = requests.post(url, json=body, timeout=600); r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:
            print("retry", t, e, flush=True); time.sleep(5 * (t + 1))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--url", default="http://localhost:8818/v1/chat/completions")
    ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--par", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")][: a.limit or None]
    os.makedirs(a.outdir, exist_ok=True)
    chunks = [(i, data[s: s + a.chunk]) for i, s in enumerate(range(0, len(data), a.chunk))]
    todo = [(i, c) for i, c in chunks if not os.path.exists(os.path.join(a.outdir, f"chunk{i:04d}.jsonl"))]
    print(f"{len(data)} samples, {len(chunks)} chunks, {len(todo)} to do", flush=True)
    with ThreadPoolExecutor(a.par) as ex:
        for ci, chunk in todo:
            t0 = time.time()
            raws = list(ex.map(lambda x: clean(ask(a.url, x, a.think)), chunk))
            path = os.path.join(a.outdir, f"chunk{ci:04d}.jsonl")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                for x, raw in zip(chunk, raws):
                    o = strip_tail_extension(x["draft"], raw)
                    f.write(json.dumps({**x, "clean_target": o, "raw_label": raw,
                                        "changed": o != " ".join(x["draft"].split())}, ensure_ascii=False) + "\n")
            os.replace(path + ".tmp", path)
            print(f"chunk {ci} done: {len(chunk)} in {time.time() - t0:.0f}s, changed "
                  f"{sum(r != ' '.join(x['draft'].split()) for x, r in zip(chunk, raws)) / len(chunk):.2f}", flush=True)
    print("ANNOT_DONE", flush=True)


if __name__ == "__main__":
    main()
