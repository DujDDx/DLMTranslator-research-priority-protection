# Draft-and-Revise: a Diffusion-LM Reviser for On-Device Simultaneous Translation

This is the research snapshot of an ongoing project on Chinese→English simultaneous machine translation (SimulMT). It is a work in progress, and the paper is in preparation for ACL Rolling Review.

> Why this repository exists: it records the method, code, experiment outputs and their dates, as a time-stamped record of priority. See [PRIORITY.md](PRIORITY.md).

## Idea in one paragraph

A small autoregressive **drafter** writes the translation early. It is NLLB-600M fine-tuned for wait-k, run with a small k. A **diffusion language model reviser** watches a window of the most recent W=24 displayed words. It is SDAR-4B with LoRA adapters plus detection heads. Whenever more source text arrives, the reviser:
1. **detects** which displayed words are now wrong;
2. deletes those spans;
3. **re-infills** them in parallel, in variable-length slots padded with NULL.

The detector gets features from the drafter: its teacher-forced log-probability and entropy for each displayed word, and how much of the source has been covered. It also gets streaming features: each word's age and how long it has gone unchanged. Revision is cheap, so the drafter never has to wait. Revision fixes errors, so the drafter never has to be conservative.

## Main technical contributions (as of 2026-11-21)

1. **A DLM reviser for SimulMT.** Detect-then-infill on a sliding window, conditioned on drafter evidence. The system is evaluated with compute-aware latency, which counts measured GPU time.
2. **A failure analysis of parallel DLM revision.**
   - The main failure mode is conditional-independence error when parallel infill fills edit windows. In those windows the content sits on the left and NULL padding follows. Without a fix, this produces repetitions, sub-word fragments and untranslated CJK in 16.6% of outputs.
   - Drafter confidence is a poor proxy for error. Evidence-gated skipping saves compute, but it only defers corrections, so latency goes *up*.
3. **Structured slot decoding.** This replaces top-k parallel unmasking. Each slot keeps a left-to-right frontier:
   - the frontier token is always committed;
   - the commit extends past it only while confidence stays ≥ τ, and never across an uncertain token;
   - a committed NULL closes the slot;
   - an optional dedup against the left neighbour.

   Result on test500: +0.0166 COMET, and artifacts drop from 16.6% to 4.6%.
4. **Slot-prefix reveal training.** During fine-tuning, a random-length prefix of each slot is teacher-forced, so training matches the decoder's conditional. Combined with a CJK-token ban, artifacts fall further to 2.2%, the same as the baseline.
5. **Draft→revise scheduling.** Drafter words are displayed at once, and the DLM revises the window, including the fresh words, within the same step. This gives a low-latency operating point.

## Headline results (zh→en newstest2018)

The baseline is SSBD, self-speculative re-translation (arXiv 2509.21740), run on an NLLB-600M model fine-tuned for offline translation.
- CA-RAL is in seconds at 4 Chinese characters per second, including compute.
- NE is erased words divided by final length.
- MetricX is MetricX-24-hybrid-large; lower is better.

| System (pooled 1,500 sentences) | BLEU | COMET↑ | MetricX↓ | NE↓ | CA-RAL (s)↓ |
|---|---|---|---|---|---|
| SSBD m8 | 22.21 | 0.7988 | 3.843 | 1.45 | 4.11 |
| Ours k2 | 21.84 | 0.8142 | 3.142 | 1.18 | 2.20 |
| Ours k4 | 22.69 | 0.8152 | 3.123 | 0.96 | 2.47 |

On test500:
- **Ours k2 with draft→revise:** COMET 0.8188, NE 1.36, CA-RAL **1.97 s**, which is 2.1× lower than SSBD's 4.14 s.
- **Paired bootstrap:** every COMET and MetricX difference against SSBD has p < 0.001.
- **Offline ceiling:** the streaming system (≈0.819 COMET) is better than the *offline* full-sentence drafter (0.802).

Full tables are in [`docs/results/main_results.md`](docs/results/main_results.md). The running lab notebook, with diagnosis, ablations and negative results, is [`docs/results/failure_analysis.md`](docs/results/failure_analysis.md).

## Layout

```
src/reviser/      DLM reviser: training + inference (dream_edit2.py = v2 reviser, evidence.py = drafter evidence),
                  data building, earlier reviser variants (AR / diffusion / zero-shot DLM baselines)
src/drafter/      streaming simulator (stream.py), metrics (stream_metrics.py), COMET / MetricX scoring,
                  bootstrap tests, NLLB wait-k training, SSBD / re-translation baselines
analysis/         failure analysis, artifact detector, COMET paired bootstrap
scripts/          the exact experiment chains that were run (shell)
docs/             proposal (2026-11-11/14), novelty check, design notes, results, figures
docs/FILE_DATES.tsv          original modification times (UTC) of every research file, incl. backups and logs
docs/ARTIFACTS.sha256        SHA-256 of model checkpoints and training data that are NOT in this repo
docs/STREAM_AND_LOGS.sha256  SHA-256 of every streaming output and log file
outputs/          xz-compressed per-step streaming logs + COMET/MetricX segment scores for the key systems
MANIFEST.sha256   SHA-256 of every file in this repository
```

The scripts contain absolute paths from the original machine, under `/mnt/hdd2/workspace/translate/...`. They are kept unchanged, as a faithful record of what was run.

## Models and data (not included)

- **Drafter:** `facebook/nllb-200-distilled-600M`, fine-tuned for wait-k.
- **Reviser backbone:** SDAR-4B, a block-diffusion LM.
- **Metrics:** `Unbabel/wmt22-comet-da` and `google/metricx-24-hybrid-large-v2p6`.
- **Training data:** WMT18 zh-en.
- **Test data:** newstest2018: the 500-sentence test500 and an extra 1,000-sentence x1k.
- **Reviser training labels:** minimal edits produced by Qwen3-14B on windows taken from our own drafter's streaming logs. That is 75.8k windows from 37.9k sentences not used elsewhere, with k ∈ {2, 4, 6}.

Checkpoints and data are identified by their hashes in `docs/ARTIFACTS.sha256`.

## Status

Research code: unpolished, and not yet set up for reproduction. A cleaned release will accompany the paper.
