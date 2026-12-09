# AV timing × VLM sweep: run matrix

Branch `rishabh/av-timing-vlm-sweep`, started 2026-12-09 from `rishabh/soundtrack-residual` (tag
`sr-best-20261209`, 2aeeee6). Goal: improve AV over audio-only (A_cue) by tuning timing and adding a
pause-first AV preset, then compare VLMs on the same frozen picks. This file is the single record of
what is planned and what has run. Update the Status / Job / Result columns as runs finish; never
delete a row (mark it `dropped` with a reason).

Status values: `planned`, `hold`, `running`, `done`, `failed`, `dropped`.

## Rules

- **Tuning set** (`tune`): REFRAMED validation minus the 10 dev clips (84 eligible clips), membership in
  `configs/reframed_sweep_splits.json` (`clips`; `configs/reframed_splits.json` stays untouched).
  Add seeded train clips only if 86 cannot separate the finalists.
- **Dev** (10 clips): sanity check only; T00 must reproduce the frozen numbers.
- **test-v2**: the REFRAMED test clips not in the frozen 30 (up to 61), same selection rule as the
  frozen test, membership in `configs/reframed_sweep_splits.json` (`test.video_ids`). Frozen before any tuning
  result is read; run once, after the freeze below.
- **Frozen 30 test**: not rerun for selection decisions; may be reported for continuity only.
- Timing is chosen by selector-only macro F1 (±2 s) with movie-grouped 5-fold cross-validation on
  `tune`. Tie rule: within 0.005 F1 of the best, keep the simpler setting (T00 first).
- A_cue, AV_v2 and `src/utils/audio_selector.py` are not edited; every variant is a new preset or a
  new `placement` mode whose default reproduces current behaviour.
- Primary metric: selector-only F1. Generated F1, text metrics, QA accuracy: descriptive.

## Stage 0: prerequisites

| ID | Task | Status | Job / commit | Notes |
|---|---|---|---|---|
| S0.1 | Merge main's HPC setup fixes (cb950ec) into this branch | done | d778900 | `setup_env.sh` parse fix and own-env install |
| S0.2 | Tuning set in `configs/reframed_sweep_splits.json` (`clips`, subset dev) | done | `scripts/make_sweep_splits.py` | 84 clips (94 eligible − 10 dev), 10 movies, all shared with dev |
| S0.3 | test-v2 in `configs/reframed_sweep_splits.json` (`test.video_ids`, subset test_sample) | done | `scripts/make_sweep_splits.py` | 61 clips; select_test over all 91 reproduces the frozen 30 first; same 10 movies as frozen 30 |
| S0.4 | Cache tune set (VAD 6.2.3, Whisper, cues, CLIP, AST) | planned | | `hpc/slurm/sr_prepare_sweep.sbatch` SWEEP_SUBSET=dev |
| S0.5 | Cache test-v2 (same pipeline) | planned | | SWEEP_SUBSET=test; no outcomes read |
| S0.7 | Download Qwen3-VL-8B, InternVL3.5-8B-HF, Qwen3-VL-30B-A3B | planned | | `hpc/slurm/sr_download_vlms.sbatch` |
| S0.8 | Dev smoke: 4 models × U/A_cue/AV_v2, 10 dev clips | planned | | `configs/experiments/sweep_dev_vlm_smoke.toml` |
| S0.6 | Dev sanity: T00 reproduces the dev selector-only F1 recorded in the soundtrack-residual RUN_LOG for A_cue and AV_v2 on the same caches | planned | | |

## Stage A: timing and selector variants (CPU, selector-only F1 on `tune`)

Timing settings (new `placement` modes in `src/selection/two_stage.py`; T00 is the current default):

| Timing | Placement rule | Values |
|---|---|---|
| T00 | snap to nearest feasible time (current) | max_lag 3.0 s, max_lead 0.5 s |
| T01–T09 | snap, lag/lead grid | max_lag ∈ {1.5, 3, 6} × max_lead ∈ {0, 0.5, 1.5} (T05 = T00) |
| T11–T15 | fixed delay after the pause starts, capped so the narration still fits (else latest feasible start) | d ∈ {1, 2, 3, 4, 6} s |
| T21–T24 | fraction of the way into the pause, same fit cap | f ∈ {0.1, 0.2, 0.3, 0.5} |
| T31–T33 | strongest visual moment inside the first W s of the pause (shot cut, else visual novelty peak); fallback T12 | W ∈ {4, 8, whole pause} |
| T41–T42 | delay then visual: strongest visual moment at or after pause start + d | d ∈ {1, 2} |

Selectors swept: A_cue, AV_v2, and the new **AV_pf** (pause-first: pauses ranked by A_cue's score
plus λ × the pause's peak visual importance, time chosen by the timing rule). U and O have no timing.

| ID | Selector | Timings | Extra grid | Status | Job | Best timing (CV F1) |
|---|---|---|---|---|---|---|
| A1 | A_cue | T00–T42 (23) | none | planned | | |
| A2 | AV_v2 | T00–T42 (23) | none | planned | | |
| A3 | AV_v2 weights | T00 + A2 best | vn ∈ {0.25, 0.5, 1}, memory_blend ∈ {0, 0.25, 0.5} via `src/experiments/tuning.py` | planned | | |
| A4 | AV_pf | T00–T42 (23) | λ ∈ {0, 0.25, 0.5, 1} | planned | | |
| A5 | AV_pf + I(1−R) bonus | A4 best | bonus ∈ {0, 0.1, 0.25} | planned | | |
| A6 | Freeze: pick ≤ 2 finalists per selector, tag `sweep-frozen-v1` | | | planned | | |

## Stage B: VLM generation on frozen test-v2 picks (GPU, P0, temperature 0, max_new_tokens 192)

Pick sets (fixed after A6): **U**, **O**, **A_cue@T00**, **A_cue@best**, **AV_v2@T00**,
**AV_v2@best**, **AV_pf@best**. First, one selector-only test-v2 run scores all pick sets (B0).

| ID | Model | Hardware | Status | Job | Notes |
|---|---|---|---|---|---|
| B0 | (none) selector-only F1, all pick sets | CPU | planned | | primary result |
| B1 | Qwen2.5-VL-7B-Instruct @cc59489 (baseline) | 1× A100 40 GB | planned | | same as frozen tests |
| B2 | Qwen3-VL-8B-Instruct | 1× A100 40 GB | planned | | preset `qwen3-vl-8b` in `src/generation/hf_vlm.py` |
| B3 | Qwen3-VL-30B-A3B-Instruct, bf16 | 2× A100 40 GB (`c24m170-a100-2`) | planned | | no 4-bit: bitsandbytes failed on a 30B in this repo |
| B4 | InternVL3.5-8B (or MiniCPM-V 4.5) | 1× A100 40 GB | planned | | non-Qwen family; check transformers support first |
| B5 | Qwen2.5-Omni-7B (frames + native audio) | 1× A100 40 GB | planned | | optional; audio-native contrast |

Each model: smoke test on 4 dev items before the full run (record load time, peak memory, s/item).
Metrics per (model, pick set): generated F1, over-budget rate, BERTScore, CLIP text, redundancy.

## Stage C: Video-MME long VQA (descriptive, 12 videos, 36 questions)

Protocol: `configs/long_audio_qa_frozen.json` settings (max_side 224, max_new_tokens 16, 4 frames
per moment over 2 s, K = 5/min), flat allocation with timeline; scorer `scripts/evaluate_video_mme_qa.py`.
Conditions: U, V_local, A_cue@best, AV_v2@best, AV_pf@best.

| ID | Model | Status | Job | Notes |
|---|---|---|---|---|
| C1 | Qwen2.5-VL-7B | planned | | |
| C2 | Qwen3-VL-8B | planned | | |
| C3 | Qwen3-VL-30B-A3B bf16 | planned | | long videos: check image count fits memory |
| C4 | InternVL3.5-8B | planned | | if B4 runs |
| C5 | Qwen2.5-Omni-7B | planned | | optional |

## Stage D: EgoSchema caption QA (HOLD)

Caption-QA protocol from PR #30 (490 held-out questions). EgoSchema has no audio, so only U and
V_local apply; this compares VLMs as captioners, scored by QA accuracy from the captions.

| ID | Model | Status | Job | Notes |
|---|---|---|---|---|
| D1 | Qwen2.5-VL-7B | hold | | already run: captions U 0.602 / V_local 0.600 (jobs 58210, 58276) |
| D2 | Qwen3-VL-8B | hold | | |
| D3 | Qwen3-VL-30B-A3B bf16 | hold | | |
| D4 | InternVL3.5-8B | hold | | |

## Stage E: comparison (after B, C)

| ID | Output | Status |
|---|---|---|
| E1 | Selector-only F1 on test-v2 with movie-clustered bootstrap: AV_pf@best − A_cue@best, AV_v2@best − A_cue@best, each @best − @T00 (Holm) | planned |
| E2 | Model × pick-set table of generated F1 and text metrics | planned |
| E3 | Video-MME accuracy by model × condition (descriptive) | planned |
| E4 | Write-up and Agent Log entry | planned |
