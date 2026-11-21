"""FReTNA-style baseline: re-translation with a non-autoregressive model (Han et al. 2021, arXiv 2012.14681).
FReTNA's own Levenshtein-Transformer checkpoints are not public; we use the public pretrained zh->en
DA-Transformer (thu-coai/dat_base_translation_zhen, NAT, trained on full sentences like FReTNA).
At every step the whole source prefix is re-translated in one parallel (non-autoregressive) pass;
optional display mask hides the last N words while the source is incomplete.
Writes the same jsonl format as stream.py. Run with /mnt/hdd5/workspace/translate/venv_dat/bin/python."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, "/mnt/hdd5/workspace/translate/DA-Transformer")
import fs_plugins  # noqa: F401
from fs_plugins.models.glat_decomposed_with_link import GlatDecomposedLink


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/mnt/hdd5/workspace/translate/models/dat_base_translation_zhen")
    ap.add_argument("--decode", default="lookahead")
    ap.add_argument("--mask", type=int, default=0); ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    m = GlatDecomposedLink.from_pretrained(a.model, decode_strategy=a.decode, decode_beta=1).cuda().eval()
    data = [json.loads(l) for l in open(a.test, encoding="utf-8")][: a.limit or None]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a", encoding="utf-8") as f:
        for x in data:
            if x["id"] in done:
                continue
            units = [c for c in x["zh"] if not c.isspace()]; n = len(units)
            steps = []
            for g in list(range(a.stride, n, a.stride)) + [n]:
                complete = g == n
                torch.cuda.synchronize(); t0 = time.time()
                with torch.no_grad():
                    words = m.translate("".join(units[:g])).split()
                torch.cuda.synchronize(); dt = time.time() - t0
                shown = words if complete or a.mask == 0 else words[:max(0, len(words) - a.mask)]
                steps.append({"g": g, "shown": " ".join(shown), "t_drafter": dt, "t_reviser": 0.0,
                              "revised": False, "nfe": 1, "n_new": 0})
            f.write(json.dumps({**x, "k": 0, "reviser": "fretna_dat", "steps": steps}, ensure_ascii=False) + "\n"); f.flush()


if __name__ == "__main__":
    main()
