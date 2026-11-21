#!/usr/bin/env python3
"""Metrics for stream.py logs.

quality   BLEU (sacrebleu) of final outputs vs references
          (COMET is added separately when available)
stability NE = sum of erased words over all steps / sum of final lengths;
          revision rate = steps whose display erased something / steps
          (words are compared ignoring case and trailing punctuation, so a
          period attached in the next step is not counted as an erasure)
latency   RAL (Zheng et al. 2020) in source characters, using the step at
          which each final word becomes permanently displayed;
          CA-RAL in seconds: source arrives at --rate chars/s, the system clock
          advances by measured drafter + reviser compute time, so compute that
          does not keep up with the speaker adds to the delay
compute   mean drafter / reviser seconds per sentence and per step
"""
import argparse
import json
import statistics as st

import sacrebleu


PUNCT = ".,;:!?\"'”’)…"


def key(w):
    return w.rstrip(PUNCT).lower() or w


def lcp(a, b):
    a, b = [key(w) for w in a], [key(w) for w in b]
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def ral(delays, n_final, src_len):
    """delays[i] = source position/time at which final word i settled."""
    if not n_final:
        return float("nan")
    r = n_final / src_len
    tau = next((i for i, d in enumerate(delays) if d >= src_len), n_final - 1)
    return sum(delays[i] - i / r for i in range(tau + 1)) / (tau + 1)


def sentence(rec, rate):
    steps = rec["steps"]
    shown = [s["shown"].split() for s in steps]
    final = shown[-1]
    n = steps[-1]["g"]
    erase = revs = 0
    for p, c in zip(shown, shown[1:]):
        e = len(p) - lcp(p, c)
        erase += e; revs += e > 0
    T = len(shown)
    stable = [T - 1] * len(final)
    alive = [True] * len(final)
    for s in range(T - 1, -1, -1):
        m = lcp(shown[s], final)
        for i in range(len(final)):
            if alive[i] and i < m:
                stable[i] = s
            else:
                alive[i] = False
    clock, clocks = 0.0, []
    for s in steps:
        clock = max(clock, s["g"] / rate) + s["t_reviser"] + s["t_drafter"]
        clocks.append(clock)
    return {
        "final": " ".join(final), "erase": erase, "revs": revs, "steps": T - 1, "len": len(final),
        "ral": ral([steps[s]["g"] for s in stable], len(final), n),
        "ca_ral": ral([clocks[s] for s in stable], len(final), n / rate),
        "end_lag": clocks[-1] - n / rate,
        "t_dr": sum(s["t_drafter"] for s in steps), "t_rev": sum(s["t_reviser"] for s in steps),
        "n_steps": len(steps), "n_revised": sum(s["revised"] for s in steps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--rate", type=float, default=4.0, help="source characters per second")
    a = ap.parse_args()
    print(f"{'log':<44}{'n':>5}{'BLEU':>7}{'NE':>7}{'rev%':>7}{'RAL':>7}{'CA-RAL(s)':>10}"
          f"{'endlag':>8}{'dr ms/st':>9}{'rv ms/st':>9}{'revised%':>9}")
    for path in a.logs:
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        ss = [sentence(r, a.rate) for r in recs]
        bleu = sacrebleu.corpus_bleu([s["final"] for s in ss], [[r["en"] for r in recs]]).score
        steps = sum(s["n_steps"] for s in ss)
        row = {
            "n": len(ss), "BLEU": bleu,
            "NE": sum(s["erase"] for s in ss) / max(1, sum(s["len"] for s in ss)),
            "rev_rate": sum(s["revs"] for s in ss) / max(1, sum(s["steps"] for s in ss)),
            "RAL": st.mean(s["ral"] for s in ss if s["ral"] == s["ral"]),
            "CA_RAL": st.mean(s["ca_ral"] for s in ss if s["ca_ral"] == s["ca_ral"]),
            "end_lag": st.mean(s["end_lag"] for s in ss),
            "dr_ms_step": 1000 * sum(s["t_dr"] for s in ss) / steps,
            "rv_ms_step": 1000 * sum(s["t_rev"] for s in ss) / steps,
            "revised_steps": sum(s["n_revised"] for s in ss) / steps,
        }
        print(f"{path[-44:]:<44}{row['n']:>5}{row['BLEU']:>7.2f}{row['NE']:>7.3f}{row['rev_rate']:>7.1%}"
              f"{row['RAL']:>7.2f}{row['CA_RAL']:>10.2f}{row['end_lag']:>8.2f}{row['dr_ms_step']:>9.1f}"
              f"{row['rv_ms_step']:>9.1f}{row['revised_steps']:>9.1%}")
        with open(path.replace(".jsonl", ".metrics.json"), "w") as f:
            json.dump(row, f, indent=2)


if __name__ == "__main__":
    main()
