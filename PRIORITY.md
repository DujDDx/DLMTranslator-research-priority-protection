# Priority record

This file lists the ideas and results in this repository with the earliest dates we can document for them. All times are UTC. They come from file modification times on the original research machine, recorded in `docs/FILE_DATES.tsv`, and from dates written inside the documents themselves.

## Timeline

| Date (UTC) | Evidence | What it establishes |
|---|---|---|
| 2026-11-11 | `docs/proposal.md`, header "版本：2026-11-11 初稿" ("version: 2026-11-11 first draft") | Draft-and-Revise idea: a low-latency drafter plus a lightweight reviser that edits only the recent window, aimed at on-device SimulMT and compute-aware latency |
| 2026-11-12 03:52 | first logs (`logs/dl_mdlm.log`, …) | experiments start; diffusion and AR revisers compared in the pilot |
| 2026-11-14 14:00–14:46 | `docs/novelty_check.md`, `docs/proposal.md` §0.5 | positioning fixed: compute-aware latency and resource use versus re-translation (SSBD) and NAR re-translation; diffusion reviser 8–19× faster than an AR reviser in the pilot |
| 2026-11-16 15:21 | checkpoint `dream_edit` (SHA-256 in `docs/ARTIFACTS.sha256`) | first trained DLM edit reviser (Dream-7B, LoRA, detection head) |
| 2026-11-18 00:27 | checkpoint `edit_sdar4` | SDAR-4B edit reviser |
| 2026-11-18 07:53 | `src/drafter/stream.py` (pre-SSBD backup dated in FILE_DATES) | SSBD baseline implemented in the same streaming simulator |
| 2026-11-18 11:27 | `docs/results/reviser_v2_design.md` | v2 reviser design: drafter-evidence embedding (teacher-forced logprob, entropy, coverage), age and staleness features, draft-anchored soft mask, coverage-conditioned length, flicker-aware self-correction, on-policy labels |
| 2026-11-18 12:45 | `src/reviser/evidence.py` | drafter evidence pass implemented |
| 2026-11-19 11:37 | checkpoint `v2_sdar4_A` | v2 reviser trained |
| 2026-11-20 01:09 | checkpoint `v2_sdar4_Afixw` (SHA-256 in `docs/ARTIFACTS.sha256`) | v2 reviser with evidence, coverage and flicker-weighted loss |
| 2026-11-20 (before 16:00) | `docs/results/failure_analysis.md` §1–4 | diagnosis: conditional-independence errors of parallel masked-diffusion infill in left-aligned NULL-padded edit slots cause 16.6% artifacts |
| 2026-11-20 16:00 onward | `src/reviser/dream_edit2.py` (`_slot_decode`), failure_analysis §5–8 | **structured slot decoding**: per-slot left-to-right frontier, threshold extension, NULL closes the slot, left-neighbour dedup |
| 2026-11-20 18:03 | checkpoint `v2_sdar4_Afixwrv` (SHA-256 in `docs/ARTIFACTS.sha256`) | **slot-prefix reveal training** (`--p-reveal`) |
| 2026-11-20 19:22 | `src/drafter/metricx_score.py`, failure_analysis §11–14 | independent MetricX-24 confirmation; pooled 1,500-sentence significance against SSBD |
| 2026-11-21 04:45 | `src/drafter/stream.py` (`--order dr`, `--rev-skip`), failure_analysis §19–21 | **draft→revise scheduling** (low-latency point: 1.97 s CA-RAL against SSBD's 4.14 s); negative result for evidence-gated skipping |
| 2026-11-21 07:46:25 | Bitcoin block 976869 (OpenTimestamps proof `MANIFEST.sha256.ots`, see `TIMESTAMP.md`) | **external, independent upper bound** on the existence of every file and artifact hash in snapshot `a3bb9b6` |
| 2026-11-21 | `docs/results/related_work_check.md` | novelty check against 2025–2026 work (SpecRef, Speculative Correction, CDLM, DreamOn, DELA, Entropy-Valley, CoCommit, PDO, SSBD) |

## How to verify

1. **Repository content.** Every file in this repository is hashed in `MANIFEST.sha256`. Check it with `sha256sum -c MANIFEST.sha256`. The git commit hash in turn fixes the manifest.
2. **Artifacts not included** (model checkpoints, training data, the full set of streaming logs). Their SHA-256 hashes are in `docs/ARTIFACTS.sha256` and `docs/STREAM_AND_LOGS.sha256`. The authors can produce the original files on request, and anyone can check them against these hashes.
3. **Results.** Rescoring the final outputs in `outputs/*.jsonl.xz` gives the tables in `docs/results/` (`src/drafter/stream_metrics.py`, `make_tables.py`, `comet_score.py`, `metricx_score.py`).
4. **Time.**
   - Git commit dates are set by the committer, so on their own they do not prove anything.
   - Independent time evidence comes from the time the repository was pushed to GitHub, and from any external timestamp of the commit hash or of `MANIFEST.sha256`, such as an OpenTimestamps proof, a Zenodo or Software Heritage archive, or a preprint.
