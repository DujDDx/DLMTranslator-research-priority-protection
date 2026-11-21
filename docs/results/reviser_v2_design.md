# Reviser v2: Streaming-Aware Edit Diffusion

All pretrained DLM weights (Dream-7B / SDAR-4B) and the v1 LoRA + detect head are kept.
Every new module is zero-initialised, so at step 0 v2 behaves exactly like v1.

| # | Starting point (paper) | What the original does | Our change (specific to simultaneous revision) | Bottleneck it targets |
|---|---|---|---|---|
| A | Confidence-based error detection (general) | Uses the reviser's own hidden states | **Drafter evidence embedding.** The drafter re-scores the shown text under the *current* source prefix (word logprob, min, entropy). Each word also gets **age** (steps shown unchanged) and **staleness** (source chars that arrived after it was written). The drafter's cross-attention **coverage** of each source char is added to the source-token embeddings. All of these go through a zero-init MLP into the input embeddings. | Detection P 0.41 / R 0.53; the reviser cannot see what the new source contradicts or what was left untranslated. |
| B | Soft-Masked DLM (2510.17206) | Mixes [MASK] with the model's own top-k from the previous step | **Draft-anchored soft mask.** At step 0, an edit slot mixes [MASK] with the *original draft token*. In plain generation this anchor does not exist, but in revision we know it. The mixing weight λ = g(detect prob, age, staleness) is learned, so confident errors get more mask and old words keep more of their anchor (less flicker). From step 1 on, the SM top-k mixture is used. | Infill EM 0.44; the original-word information is discarded. |
| C | FlexMDM (2509.01025) / Edit Flows (2506.09018) | Insertion count per gap, predicted from hidden states | **Coverage-conditioned length head.** For both replacements and insertions, it predicts the number of new tokens (0..16) from the gap's hidden state plus the **uncovered source mass** (C) aligned to that gap. This removes the fixed G=3 / I=6 slots and NULL padding. | Omissions (streaming BP 0.82); I=6 cannot restore long missing spans. |
| D | ReMDM (2503.00307) / P2 (2502.03540) | Remasks low-confidence tokens to improve generation quality | **Flicker-aware self-correction.** The detect head acts as planner, but may remask **only slots filled in this step**, never text that was already accepted and shown, so self-correction adds no flicker. At most 2 rounds, with early exit. The planner is trained on-policy (the model's own fills as input). | Infill errors compound; the model cannot fix its own mistakes. |
| E | — | — | **Matched on-policy data + flicker-weighted loss.** Windows come from our NLLB-wk drafter's own streaming logs: 37.9k unseen sentences, k ∈ {2,4,6}, 75.8k windows labelled by Qwen3-14B minimal edits. False positives on high-age words get a larger detection-loss weight (they cost visible flicker). | v1 trained on offline re-translation logs, which is a distribution mismatch. |

Inference cost: A adds one teacher-forced drafter pass (about 10 ms, the same as SSBD's verify pass). C and D add at most 2 DLM passes, only when detection fires.

Ablation plan (SDAR-4B, dev200, k=4): v1, +E, +E+A, +E+A+B, +E+A+B+C, full.
Final: Dream-7B full v2 on test500, k ∈ {2,4,6}, against SSBD (nllb_off, mask 3/5) on BLEU, NE and CA-RAL, with paired bootstrap.
