# Novelty check (2026-11-21)

Our claims, compared with the closest prior work found by web search. Risk levels:
- **none**: nothing found.
- **partial**: the idea exists elsewhere, so we have to cite it and state the difference.
- **taken**: not novel on its own.

## 1. Problem: DLM reviser for (on-device) simultaneous MT — risk: none found

We found no paper that uses a diffusion language model as the reviser/editor in simultaneous MT. The closest work is all autoregressive (AR) or reinforcement-learning (RL) based:

- **Re-translation** (Arivazhagan et al. 2020, arXiv 1912.03393 / 2004.03643). This is the paradigm our display and NE metric come from.
- **SSBD** (arXiv 2509.21740). The same AR model re-translates, using the previous output as a speculative draft, with mask-k display. This is our baseline.
- **Revision-controllable decoding** (arXiv 2310.04399) and **Opportunistic decoding with timely correction** (arXiv 2005.00675). Both are AR.
- **PDO** (arXiv 2609.26427, PKU + Timekettle, Sept 2026). An RL reward for revision-capable streaming S2TT. It counts only content that survives later revisions, plus a finalization-aware latency, which is close in spirit to our stable-word CA-RAL. It is AR, uses no DLM, and works on speech.
- **NAST** (EMNLP 2023, arXiv 2310.14883). Non-autoregressive streaming with CTC. It does not revise its output.
- **IWSLT 2026**: compute-aware evaluation, and a revision mode is allowed through Simulstream. No DLM systems were found.

## 2. AR drafter + masked-diffusion refiner — risk: partial (must cite)

- **SpecRef** (arXiv 2606.27474, IIIT-H/Microsoft, June 2026)
  - Setup: Phi-2 writes the draft, and LLaDA-8B refines the 60% of tokens where the drafter's entropy is highest.
  - Training-free and offline. Tasks are code and math only.
  - It reports **"refinement tension"**: the refiner makes drafts worse (BBH 82.8 → 80.4), because entropy is "a noisy signal of actual error".
- **Speculative Correction** (arXiv 2608.02625, NUS, July 2026)
  - Setup: LLaDA2.1 drafts with diffusion, then edits globally using a confidence threshold.
  - Training-free and offline, on reasoning and code.
  - On GSM8K it fixed 217 answers and broke 101.
- **TiDAR** (arXiv 2511.08923): drafts with diffusion, samples autoregressively. Aimed at speed.

How we differ:
- streaming re-revision under a growing source prefix;
- a *trained* detector that uses drafter evidence (teacher-forced NLLB logprob/entropy, source coverage) and stream features (age, stale);
- variable-length slot infill;
- applied to MT.

**Positioning hook:** both papers observe that the refiner damages good drafts. Our failure analysis explains part of the mechanism: conditional-independence errors in parallel infill. It also shows that drafter confidence is a poor proxy for errors: our evidence-gated skip failed in the same way SpecRef's entropy selection does. Structured slot decoding is our fix.

## 3. Error-aware detection — risk: partial

- **CDLM**, Corrective Diffusion LMs (arXiv 2512.15596, NeurIPS 2026)
  - Visible tokens are randomly swapped with α=0.1, and the model is supervised to recover the clean token.
  - Positions are re-masked when the LM's own token probability is ≤ τ.
  - It has no separate head, keeps length fixed, and is evaluated on code and math.
- **PRISM**: a self-correction head. It is concurrent with CDLM, which cites it.

How we differ: we use a separate detection head trained on real drafter errors. The labels come from aligning drafts to references, rather than from uniform random swaps. The head also takes the drafter-evidence and coverage features.

## 4. Variable-length editing / length in diffusion MT — risk: partial

- **DreamOn** (ICLR 2026, arXiv 2602.01326): `[expand]` and `[delete]` tokens let the masked canvas grow or shrink during infilling.
- **DELA** (arXiv 2610.32096, Oct 2026)
  - A 200M controller issues INSERT/DELETE/REMASK/STOP edits on top of a frozen DLM.
  - The draft comes from the same model. Tasks are math and code.
- **ME-DLM** (ICML 2026, arXiv 2605.09603) and **DID** deletion-insertion diffusion (ICLR 2026, arXiv 2603.23507).
- **Entropy-Valley** (EMNLP 2026, arXiv 2608.22274, PKU)
  - Picks the target length for LLaDA MT by mean all-mask entropy over candidate lengths, on WMT22 zh-en / en-zh / en-de.
  - Finding: length matters more than unmasking order.
  - It is offline and does not revise a draft.

How we differ: NULL-padded slots on a span that has been detected and deleted. A committed NULL closes the slot. This is in the same family as DreamOn's delete token and EOS padding. **It should not be claimed as novel on its own**; present it as a design choice and cite DreamOn and Entropy-Valley.

## 5. Structured slot decoding (the parallel-decoding fix) — risk: partial

- Failure mode already documented:
  - **ParallelBench** (arXiv 2510.04767);
  - **"Parallelism and generation order in MDLMs"** (arXiv 2601.15593), which finds left-to-right order usually works best;
  - **Mean-Field Parallel Decoding** (arXiv 2606.15805).
- Threshold commit: **Fast-dLLM** (arXiv 2505.22618).
- **CoCommit, "Don't Commit Alone"** (arXiv 2607.04469, July 2026)
  - Targets the same joint-commit error, measured as total correlation.
  - Fix: a learned marker plus re-running the last 3 layers so that co-committed tokens can attend to each other.
  - Commit sets are not contiguous, and there is no left-to-right chain.
- **Plan, Verify and Fill** (arXiv 2601.12247): another structured parallel decoder.

What is ours:
- Each slot has a left-to-right frontier.
- The frontier token is always committed. The commit then extends past it only while confidence stays ≥ τ, and never across an uncertain token.
- A NULL closes the slot.
- Dedup against the left neighbour.
- **Slot-prefix reveal training**, so that training matches this decoder's conditional.

The decoder alone is close to "Fast-dLLM threshold + left-to-right inside a block". The novelty is in:
1. the diagnosis specific to edit windows (left-aligned content followed by NULL);
2. decoder and training designed together;
3. +0.0166 COMET, with artifacts down from 16.6% to 2.2%.

## 6. Latency mechanisms — risk: none, but minor

- **Draft→revise ordering**: a systems/engineering contribution.
- **Evidence-gated skip**: a negative result. The finding that skipping only defers corrections and so increases stabilisation delay is useful as analysis.

## Recommended framing for the paper

1. Main contribution: the first DLM-reviser system for simultaneous MT, measured with compute-aware latency. Both operating points beat SSBD significantly on COMET and MetricX:
   - k2 draft→revise: 1.97 s CA-RAL, against 4.14 s for SSBD;
   - k4: best quality.
   The streaming system even exceeds the *offline* drafter.
2. A failure analysis of DLM revision: conditional-independence errors in parallel infill, and drafter confidence as a poor proxy for errors. Link this explicitly to the "refinement tension" and broken drafts reported by SpecRef and Speculative Correction.
3. A fix: structured slot decoding plus slot-prefix reveal training. Position it against Fast-dLLM, CoCommit, DreamOn and CDLM, and do not claim the generic pieces.
4. Must-cite list: SSBD, re-translation, PDO, SpecRef, Speculative Correction, CDLM, DreamOn, DELA, Entropy-Valley, CoCommit, Fast-dLLM, ParallelBench, Edit Flows, NAST.
5. Scoop risk: AR+DLM refinement is a crowded area in 2026. Re-run this check shortly before the ARR deadline (2027-01-04).
