# Failure analysis: Afixw k4 th0.7 +final-rev vs SSBD m8 (pooled 1500 = test500 + x1k)

Per-sentence COMET (wmt22-comet-da). Scripts: `analysis/fail1.py`, `analysis/artifacts.py`.

## 1. Where we lose
- mean ΔCOMET −0.0012; 14.8% sentences worse by >0.05, 14.5% better by >0.05 (high variance, not a uniform deficit).
- By source length: short (<30 chars) +0.0071; 30–100 chars −0.003…−0.006; >100 chars −0.0092 with length ratio 0.90 (omission in long sentences).
- Of the worse sentences on test500: 59% the wait-k drafter alone was also bad (unfixed drafter errors), **49% the reviser made the output worse than the drafter alone** (reviser-introduced damage).

## 2. Dominant failure: degenerate parallel infill
Final outputs with surface artifacts (adjacent duplicate words, duplicated sub-word fragments such as
"congratulatoryatory", "Povertyiationiation", ",,", untranslated CJK):

| system | any artifact |
|---|---|
| SSBD m8 / drafter-only k4 | 2.4% |
| v2-A th0.6 | 6.0% |
| Afixw th0.6 | 13.0% |
| Afixw th0.6 +fr | 18.4% |
| Afixw th0.7 +fr | 16.6% |

- Artifact sentences (244/1500): ours 0.7218 vs SSBD 0.7476 (Δ −0.0258).
- Clean sentences (1256/1500): ours 0.8123 vs SSBD 0.8088 (**Δ +0.0035**).
- So if degenerate fills are removed the method is expected to be *better* than SSBD.

## 3. Root cause
- Infill decodes all slot tokens of a window in S=2 forward passes (ceil(n/2) tokens committed per pass),
  i.e. adjacent tokens are sampled from independent marginals (the conditional-independence error of
  masked-diffusion parallel decoding).
- Afixw was trained with `use=ev,cov,fpw` only: the fill head only ever saw *fully masked* slots (no
  sc/sm two-pass), so even the second pass conditions on a partially filled slot it never trained on.
- nodrop enlarged slots (more tokens per pass) → artifact rate 6% → 13%; final-rev adds another pass of
  the same decoder → 18%.
- Slot targets are left-aligned (content, then NULL padding); independent prediction cannot coordinate
  where content ends → duplicated tail sub-words and dropped words.

## 4. Fixes under test (2026-11-20)
- A. Structured slot decoding (training-free, `--rev-dec slot|slotdd|conf --rev-tau`): left-to-right
  frontier per slot, confident parallel commits only (Fast-dLLM-style threshold), NULL closes the slot,
  optional left-neighbour dedup. Chain `reviser/chain_dec.sh`.
- B. Slot-prefix reveal fine-tuning (`--p-reveal 0.5`) so the fill head learns the frontier conditional.
  Checkpoint `v2_sdar4_Afixwrv`. Chain `reviser/chain_next.sh`.
- C. Drafter-verified acceptance (`--rev-gate δ [--rev-gate-mode mean|min]`): the AR drafter re-scores
  the old vs revised window (same teacher-forced pass used for evidence); reject revisions whose
  drafter likelihood collapses.

## 5. Result: structured slot decoding (dev200, Afixw k4 th0.7 +fr, training-free)

| decoding | BLEU | COMET | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|
| SSBD m8 | – | 0.7973 | – | – | 3.0% |
| topk S=2 (old) | 22.27 | 0.8065 | 1.62 | 2.65 | 19.0% |
| topk S=4 | 21.81 | 0.8027 | 1.52 | 2.64 | 11.5% |
| conf τ0.9 (unstructured Fast-dLLM) | 21.82 | 0.8027 | 1.49 | 2.83 | 9.5% |
| slot τ0.9 | 22.16 | 0.8177 | 0.96 | 2.59 | 10.0% |
| slotdd τ0.7 | 22.36 | 0.8184 | 1.02 | 2.61 | 8.5% |
| slotdd τ0.9 | 22.37 | 0.8184 | 0.99 | 2.60 | 8.0% |
| **slotdd τ0.95** | 22.21 | **0.8200** | 0.97 | 2.65 | 7.0% |

More NFE alone (S=4) or unstructured confidence decoding do not help; the left-aligned slot structure is
what matters. Flicker drops ~40% because fewer degenerate fills get displayed and later erased.

## 6. Drafter-verified gate (C) on top of slotdd τ0.95 (dev200)

| gate | BLEU | COMET | NE | artifacts |
|---|---|---|---|---|
| none | 22.21 | 0.8200 | 0.97 | 7.0% |
| δ=0.5 | 21.76 | 0.8100 | 0.77 | 5.0% |
| δ=0.2 | 20.08 | 0.8009 | 0.55 | 4.0% |

The AR drafter prefers its own wording and also vetoes correct revisions → quality loss. Kept only as an
optional flicker/quality knob, not part of the main method.
Next: CJK-token ban in infill (`--rev-nocjk`, target-language constraint; 2% of outputs had leftover CJK),
latency curve k2/k3/k4/k6 (`reviser/chain_lat.sh`).

## 7. Test confirmation: test500, Afixw k4 th0.7 +fr + slotdd τ0.95 (no retraining)

| system | BLEU | COMET | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|
| SSBD m8 | 21.77 | 0.8022 | 1.30 | 4.14 | 2.4% |
| ours, old topk decoding | 21.94 | 0.8029 | 1.48 | 2.53 | 16.6% |
| **ours, slotdd τ0.95** | **22.49** | **0.8190** | **0.93** | **2.46** | 4.4% |

Paired bootstrap vs SSBD m8: ΔCOMET **+0.0168** CI [+0.0109, +0.0229] p<0.001; ΔBLEU +0.71 CI [−0.55, +2.16] p 0.13.
vs old decoding: ΔCOMET +0.0161 p<0.001.
→ Better than SSBD on quality (COMET, significant), flicker (−28%) and latency (−1.7 s) simultaneously.
x1k confirmation running (pooled 1500 test pending).

## 8. Pooled 1500 (test500 + x1k): Afixw k4 th0.7 +fr + slotdd τ0.95

| system | BLEU | COMET | chrF | chrF++ | NE | CA-RAL |
|---|---|---|---|---|---|---|
| SSBD m8 | 22.21 | 0.7988 | 52.69 | 49.74 | 1.45 | 4.11 |
| ours, old topk decoding | 22.30 | 0.7976 | 53.26 | 50.28 | 1.60 | 2.54 |
| **ours, slotdd τ0.95** | 22.26 | **0.8151** | **54.31** | **51.30** | **0.97** | **2.54** |

- COMET vs SSBD m8: **+0.0163** CI [+0.0130, +0.0197] p<0.001 (x1k alone +0.0161 p<0.001; test500 +0.0168 p<0.001).
- chrF +1.6 agrees with COMET; BLEU flat. Length ratio 1.025 vs 0.999 (old decoding 0.961 → omissions fixed).

## 9. Slot-prefix reveal fine-tune (Afixwrv, dev200, k4 th0.7 +fr)

| ckpt + decoding | BLEU | COMET | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|
| Afixw slot0.9 | 22.16 | 0.8177 | 0.96 | 2.59 | 10.0% |
| Afixwrv slot0.9 | 22.51 | 0.8177 | 0.88 | 2.46 | 4.5% |
| Afixw slotdd0.9 | 22.37 | 0.8184 | 0.99 | 2.60 | 8.0% |
| Afixwrv slotdd0.9 | 22.18 | 0.8175 | 0.88 | 2.45 | 4.0% |
| Afixwrv topk | 21.77 | 0.8029 | 1.66 | 2.61 | 15.5% |

Reveal training halves artifacts and lowers NE / latency; COMET unchanged. Test500 / k-curve queued (`chain_rv.sh`).

## 10. Latency curve, Afixw slotdd0.95 + CJK ban (dev200)

| k | BLEU | COMET | NE | CA-RAL |
|---|---|---|---|---|
| 2 | 21.41 | 0.8181 | 1.09 | 2.24 |
| 3 | 21.62 | 0.8170 | 1.06 | 2.48 |
| 4 | 22.24 | 0.8203 | 0.97 | 2.66 |
(SSBD m8 dev200 COMET 0.7973.) Even k2 is far above SSBD in COMET at about half the latency.
- BLEU vs SSBD m8 (pooled 1500): dBLEU +0.05 CI [-0.67,+0.89] p 0.401

## 11. MetricX-24 hybrid-large (lower = better; independent of COMET), pooled 1500

| system | test500 | x1k | pooled | Δ vs SSBD m8 |
|---|---|---|---|---|
| SSBD m8 | 3.793 | 3.868 | 3.843 | – |
| ours, old topk decoding | 3.880 | 4.032 | 3.981 | +0.139 CI [−0.000, +0.263] (worse) |
| **ours, slotdd τ0.95** | **3.030** | **3.126** | **3.094** | **−0.748** CI [−0.878, −0.624] p<0.001 |

COMET, chrF and MetricX all agree: slot decoding is significantly better than SSBD; BLEU is a tie.
Scorer: `drafter/metricx_score.py` (.venv_comet, PYTHONNOUSERSITE=1; model on hdd5).

## 12. Final config: Afixwrv + slotdd τ0.95 + CJK ban, th0.7 +fr

| set | k | BLEU | NE | CA-RAL | artifacts | COMET |
|---|---|---|---|---|---|---|
| test500 | 2 | 21.59 | 1.13 | 2.18 | – | pending |
| test500 | 3 | 22.76 | 0.97 | 2.31 | 2.4% | 0.8189 |
| test500 | 4 | 22.61 | 0.88 | 2.38 | 2.2% | 0.8192 |
| test500 | 6 | 22.65 | 0.78 | 2.75 | – | pending |
| pooled 1500 | 2 | 21.84 | 1.18 | 2.20 | | pending |
| pooled 1500 | 3 | 22.25 | 1.06 | 2.37 | | pending |
| pooled 1500 | 4 | 22.69 | 0.96 | 2.47 | | pending |
| SSBD m3 / m8 pooled | – | 22.21 | 2.43 / 1.45 | 3.47 / 4.11 | | – / 0.7988 |

## 13. Second-round failure analysis (test500, final config k4 vs SSBD m8)
- mean ΔCOMET +0.0170; worse>0.05: 31 sents, better>0.05: 97.
- Of worse: artifacts only 3%; drafter-also-bad 68%; length >1.15x SSBD in 23% → leftover anticipatory
  hallucinated tails from wait-k drafter at sentence end (e.g. "…said major challenge for the country."
  for a source ending in 表示) that the single final pass does not delete; some reordering garbage and
  number fragments ("6,0").
- Next: final-pass knobs (own detection threshold, larger window, iterate until stable) — `chain_fp.sh`.

## 14. Final config, pooled 1500 vs SSBD m8 (COMET higher better, MetricX lower better)

| k | BLEU | NE | CA-RAL | COMET (Δ, p) | MetricX (Δ, p) |
|---|---|---|---|---|---|
| SSBD m8 | 22.21 | 1.45 | 4.11 | 0.7988 | 3.843 |
| 2 | 21.84 | 1.18 | **2.20** | 0.8142 (+0.0154, p<0.001) | 3.142 (−0.701, p<0.001) |
| 3 | 22.25 | 1.06 | 2.37 | 0.8145 (+0.0157, p<0.001) | 3.134 (−0.709, p<0.001) |
| 4 | **22.69** | **0.96** | 2.47 | **0.8152** (+0.0163, p<0.001) | **3.123** (−0.720, p<0.001) |

test500 k6: BLEU 22.65, NE 0.78, CA-RAL 2.75, COMET 0.8213, MetricX 2.972.
Even k2 (≈ half SSBD latency) is significantly better than SSBD on both neural metrics.

## 15. Final-pass knobs (dev200, final config k4)

| variant | BLEU | COMET | NE | CA-RAL |
|---|---|---|---|---|
| base (1 pass, th0.7, W24) | 22.30 | 0.8182 | 0.87 | 2.45 |
| final-th 0.6 / 0.5 / 0.4 | 22.21 / 22.34 / 22.69 | 0.8176 / 0.8180 / 0.8196 | 0.91 / 0.96 / 0.99 | 2.52 / 2.60 / 2.66 |
| final-window 40 | 22.49 | 0.8206 | 0.92 | 2.50 |
| final-iters 2 | 22.40 | 0.8214 | 0.92 | 2.48 |
| th0.5 + W40 + iters2 | 22.55 | 0.8231 | 1.15 | 2.77 |
Gains are within dev200 noise (±~0.008); final-iters 2 is cheapest → being checked on test500 (`chain_k1.sh`), plus k1.
- BLEU boot vs SSBD m8: t1500_nllbwk_k4_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk.jsonl n 1500 dBLEU +0.48 CI [-0.19,+1.14] p 0.087
- BLEU boot vs SSBD m8: t1500_nllbwk_k2_v2sdar4_Afixwrv_th0.7_fr_slotdd0.95cjk.jsonl n 1500 dBLEU -0.36 CI [-1.09,+0.40] p 0.160

## 16. k1 and final-iters 2

| set | k | variant | BLEU | COMET | NE | CA-RAL |
|---|---|---|---|---|---|---|
| dev200 | 1 | base | 20.54 | 0.8132 | 1.27 | 2.11 |
| dev200 | 1 | fit2 | 20.69 | 0.8169 | 1.31 | 2.11 |
| dev200 | 2 | fit2 | 22.09 | 0.8188 | 1.21 | 2.26 |
| test500 | 2 | fit2 | 21.57 | 0.8206 | 1.16 | 2.16 |
| test500 | 4 | fit2 | 22.62 | 0.8201 | 0.92 | 2.35 |
- final-iters 2 vs 1 on test500: ΔCOMET +0.0009 (k4, p 0.02), +0.0007 (k2, p 0.08) → negligible; keep 1 pass.
- k1 buys only −0.1 s vs k2 at a clear quality cost → k2 is the knee of the latency curve.
- Remaining latency is mostly stabilisation delay (RAL in chars), not reviser compute (~0.3 s).
Next (chain_rv2.sh): full-epoch reveal fine-tunes (p_reveal 0.5 / 0.8) + test500 component ablations.

## 17. Full-epoch reveal fine-tunes (dev200) — no gain, keep Afixwrv
| ckpt | k | BLEU | COMET | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|---|
| Afixwrv (1500 steps, p0.5) | 4 | 22.30 | 0.8182 | 0.87 | 2.45 | – |
| Afixwrv5e (1 epoch, p0.5) | 4 | 22.28 | 0.8181 | 0.85 | 2.54 | 3.0% |
| Afixwrv8e (1 epoch, p0.8) | 4 | 21.92 | 0.8158 | 0.88 | 2.47 | 4.5% |
| Afixwrv5e | 2 | 21.82 | 0.8180 | 1.03 | 2.24 | 3.0% |
| Afixwrv8e | 2 | 21.29 | 0.8167 | 1.09 | 2.15 | 2.5% |

## 18. Component ablation (test500, k4, th0.7 +final-rev; COMET Δ vs previous row by paired bootstrap)
| system | BLEU | COMET | MetricX↓ | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|---|
| SSBD m8 | 21.77 | 0.8022 | 3.793 | 1.30 | 4.14 | 2.4% |
| Afixw, top-k parallel infill (old) | 21.94 | 0.8029 | 3.880 | 1.48 | 2.53 | 16.6% |
| + structured slot decoding τ0.95 | 22.53 | 0.8195 (+0.0166, p<.001) | 3.035 | 0.88 | 2.41 | 4.6% |
| + left-neighbour dedup | 22.49 | 0.8190 (−0.0005, p .10) | 3.030 | 0.93 | 2.46 | 4.4% |
| + CJK ban | 22.48 | 0.8191 | 3.061 | 0.93 | 2.47 | 4.0% |
| + slot-prefix reveal training (= final) | 22.61 | 0.8192 (+0.0001) | **2.999** | 0.88 | **2.38** | **2.2%** |
- Slot decoding carries the quality gain; dedup/CJK/reveal are artifact-hygiene: artifacts 4.6% → 2.2% (= SSBD level).
- Length ratio vs ref: wait-k drafter alone 1.19 (22% >1.3x) → final 1.04 (8.6%), SSBD 1.04 (7.2%): tails are mostly fixed.
- The streaming system (0.819) beats the *offline* full-sentence drafter (NLLB-wk k=∞ 0.8022 = SSBD) → reviser acts as a
  post-editor beyond the drafter ceiling.

## 19. Latency decomposition (test500 final config, CA-RAL s)
| | full | reviser compute = 0 | all compute = 0 |
|---|---|---|---|
| k2 final | 2.18 | 1.91 | 1.84 |
| k4 final | 2.38 | 2.12 | 2.05 |
| k2 drafter only | 1.58 | 1.58 | 1.51 |
- k2: reviser compute +0.27 s, stabilisation (words changed later) +0.33 s over the drafter-only floor.
- Next (`chain_ord.sh`): (a) draft-then-revise order — drafter words displayed immediately, DLM revises window incl. fresh
  words in the same step (removes reviser compute from the path of unchanged words, revises fresh words one step earlier);
  (b) evidence-gated skip — DLM not invoked when the drafter's re-scored min word logprob over the window > γ.

## 20. Latency mechanisms (dev200, final config)
| variant | k | BLEU | COMET | NE | CA-RAL | DLM calls skipped |
|---|---|---|---|---|---|---|
| base (revise→draft) | 1 | 20.54 | 0.8132 | 1.27 | 2.11 | – |
| draft→revise (dr) | 1 | 20.99 | 0.8124 | 1.66 | 2.06 | – |
| base | 2 | 22.01 | 0.8189 | 1.15 | 2.23 | – |
| dr | 2 | 21.24 | 0.8156 | 1.49 | 2.12 | – |
| dr, revise only when drafter added words | 2 | 20.97 | 0.8117 | 1.34 | 2.16 | – |
| evidence skip γ=−2 / −3 / −5 | 2 | 21.65 / 21.22 / 20.96 | 0.8147 / 0.8094 / 0.8013 | 1.14 / 1.01 / 0.85 | 2.27 / 2.27 / 2.38 | 25% / 37% / 63% |
| dr + skip −3 | 2 | 21.12 | 0.8100 | 1.37 | 2.24 | 39% |
| base | 4 | 22.30 | 0.8182 | 0.87 | 2.45 | – |
| dr | 4 | 22.32 | 0.8203 | 1.10 | 2.41 | – |
- **Evidence-gated skipping fails, and instructively**: it saves DLM compute but *raises* CA-RAL (2.23 → 2.27–2.38) and
  lowers COMET; skipped corrections are not avoided, only deferred, so words settle later. The drafter's own confidence is
  not a proxy for "no error" (the reviser mostly fixes errors the drafter is confident about).
- Conversely, revising earlier (dr) lowers stabilisation delay a little (−0.04 to −0.11 s) at the price of flicker
  (fresh words shown, then corrected). Latency is near-saturated: remaining 0.6 s over the drafter floor is ~half compute,
  ~half genuine corrections. dr k2/k3/k4 being checked on test500 (`chain_ord5.sh`).

## 21. Draft→revise order on test500 (final config)
| k | order | BLEU | COMET | NE | CA-RAL | artifacts |
|---|---|---|---|---|---|---|
| 2 | revise→draft | 21.59 | 0.8199 | 1.13 | 2.18 | 2.6% |
| 2 | **draft→revise** | 21.56 | 0.8188 (−0.0011, p .20) | 1.36 | **1.97** | 2.4% |
| 3 | revise→draft | 22.76 | 0.8189 | 0.97 | 2.31 | 2.4% |
| 3 | draft→revise | 21.90 | 0.8170 | 1.20 | 2.07 | 2.2% |
| 4 | revise→draft | 22.61 | 0.8192 | 0.88 | 2.38 | 2.2% |
| 4 | draft→revise | 22.67 | 0.8181 | 1.11 | 2.29 | 1.4% |
| SSBD m8 | – | 21.77 | 0.8022 | 1.30 | 4.14 | 2.4% |
- On test500 the gain is larger than on dev200: k2 dr = **1.97 s CA-RAL (−0.21 s; 2.1× lower than SSBD)** with no
  significant COMET loss, still +0.0166 COMET over SSBD (p<0.001). NE rises to SSBD-m8 level (sub-step flashes ~0.1 s apart).
- dr k3 is dominated by dr k2. → low-latency operating point = k2 dr; quality point = k4 (or k6).
- x1k k2 dr running for pooled table (`chain_drx.sh`).
