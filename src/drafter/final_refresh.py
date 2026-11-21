"""Sentence-final biased verification ("final refresh") applied to finished stream logs.
When the source is complete, the full-sentence model verifies the displayed translation with the SSBD
acceptance rule (accept y_i while it is the argmax of (1-beta)*p_i + beta*onehot(y_i)), keeps the agreed
prefix, and re-decodes only the suffix after the first divergence. --beta 0 = keep only exact greedy
agreement; --replace = plain full re-translation of the final step.
The refresh replaces the last step's display and its compute time is added to that step.
usage: final_refresh.py --inp LOG --out LOG --model CKPT [--beta 0.2 | --replace]"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream import EncDecDrafter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--beta", type=float, default=0.2); ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    d = EncDecDrafter(a.model)
    with open(a.out, "w", encoding="utf-8") as f:
        for l in open(a.inp, encoding="utf-8"):
            r = json.loads(l)
            src = "".join(c for c in r["zh"] if not c.isspace())
            last = r["steps"][-1]
            ids = d.tok(text_target=last["shown"], add_special_tokens=False).input_ids if last["shown"] else []
            torch.cuda.synchronize(); t0 = time.time()
            new, acc = d.ssbd(src, [] if a.replace else ids, a.beta)
            torch.cuda.synchronize(); dt = time.time() - t0
            last.update(shown=" ".join(d.words(new)), t_drafter=last["t_drafter"] + dt, refresh_acc=acc, refresh_len=len(ids))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
