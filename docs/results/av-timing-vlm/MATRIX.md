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
  the tuning sets (REFRAMED val + train tune; MTG-AD tune reported separately). Tie rule: within 0.005 F1 of the best, keep the simpler setting (T00 first).
- A_cue, AV_v2 and `src/utils/audio_selector.py` are not edited; every variant is a new preset or a
  new `placement` mode whose default reproduces current behaviour.
- Primary metric: selector-only F1. Generated F1, text metrics, QA accuracy: descriptive.

## Stage 0: prerequisites

| ID | Task | Status | Job / commit | Notes |
|---|---|---|---|---|
| S0.1 | Merge main's HPC setup fixes (cb950ec) into this branch | done | d778900 | `setup_env.sh` parse fix and own-env install |
| S0.2 | Tuning set in `configs/reframed_sweep_splits.json` (`clips`, subset dev) | done | `scripts/make_sweep_splits.py` | 84 clips (94 eligible − 10 dev), 10 movies, all shared with dev |
| S0.3 | test-v2 in `configs/reframed_sweep_splits.json` (`test.video_ids`, subset test_sample) | done | `scripts/make_sweep_splits.py` | 61 clips; select_test over all 91 reproduces the frozen 30 first; same 10 movies as frozen 30 |
| S0.4 | Cache REFRAMED tuning: validation 84 (`rf-val-tune`) + train 186 (`rf-train-tune`, 2 shards) | running | 68959; 68963, 68964 → cues 68960, 68965 | `sr_prepare_sweep.sbatch` + `sr_sweep_cues.sbatch` |
| S0.5 | Cache test sets: REFRAMED test-v2 61 (`rf-testv2`), Test B 186 (`rf-train-testB`, 2 shards) | running | 68961; 68966, 68967 → cues 68962, 68968 | no outcomes read |
| S0.5b | Cache MTG-AD tuning 100 (`mtg-tune`) and test 101 (`mtg-test`), 2 shards each | running | 68969, 68970; 68972, 68973 → cues 68971, 68974 | copied from the transfer copy only; missing videos listed |
| S0.6 | Dev sanity: T00 reproduces the dev selector-only F1 recorded in the soundtrack-residual RUN_LOG for A_cue and AV_v2 on the same caches (expect 0.505 / 0.518 on VAD 6.2.3) | done: 0.505 / 0.518 reproduced | 68981 | full sweep on dev 10 → `reports/sweep/timing-dev10.json`; dev numbers are not used for decisions |
| S0.9 | Download Video-MME medium (42 videos) | running | 68982 | `configs/video_mme_medium_members.json` |
| S0.10 | Cache Video-MME medium (multilingual Whisper as for long) | done: 42/42 cached and bridged (`cache/sweep/vmme-medium-bridge`) | 69016 (whisper dl, done), 69034-69036, cues 69037 | |

## Data (memberships fixed 2026-12-09, before any tuning result)

| Set | Role | File / subset | Size |
|---|---|---|---|
| REFRAMED val tune | tuning | `reframed_sweep_splits.json` dev | 84 clips, 10 movies |
| REFRAMED train tune | tuning | `reframed_sweep_train_splits.json` dev | 186 clips, 93 movies (incl. 3 P1 movies) |
| REFRAMED test-v2 | test A (official test) | `reframed_sweep_splits.json` test_sample | 61 clips, 10 movies |
| REFRAMED Test B | test B (held-out train movies) | `reframed_sweep_train_splits.json` test_sample | 186 clips, 93 movies |
| REFRAMED frozen 30 | continuity only | `reframed_splits.json` | 30 clips |
| MTG-AD tune | tuning | `mtg_ad_sweep_splits.json` dev | 100 videos |
| MTG-AD test | test | `mtg_ad_sweep_splits.json` test_sample | 101 videos |
| Video-MME long | QA, descriptive | `video_mme_long_*` | 12 videos, 36 questions |
| Video-MME medium | QA, descriptive | `video_mme_medium_*` | 42 videos, 126 questions |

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
| A1 | A_cue | T00–T24 chosen from (T31–T42 run but excluded: they use vision; = AV_pf λ 0) | none | planned | | |
| A2 | AV_v2 | T00–T42 (23) | none | planned | | |
| A3 | AV_v2 weights | T00, T07, T11, T21, T31 | vn ∈ {0.25, 0.5, 1} × memory_blend ∈ {0, 0.25, 0.5}; weights and timing chosen jointly (`--merge-weights`) | running | 69240 mtg, 69241 rf-train, 69242 rf-val | |
| A4 | AV_pf | T00–T42 (23) | λ ∈ {0, 0.25, 0.5, 1} | planned | | |
| A5 | AV_pf + I(1−R) bonus | A4 best | bonus ∈ {0, 0.1, 0.25} | planned | | |
| A6 | Freeze: pick ≤ 2 finalists per selector, tag `sweep-frozen-v1` | | | done | | U, O, A_cue T00/T11, AV_v2 T00/T11, AV_pf0.25 T11 |

## Stage B: VLM generation on frozen test-v2 picks (GPU, P0, temperature 0, max_new_tokens 192)

Pick sets (fixed after A6): **U**, **O**, **A_cue@T00**, **A_cue@best**, **AV_v2@T00**,
**AV_v2@best**, **AV_pf@best**. First, one selector-only test-v2 run scores all pick sets (B0).

| ID | Model | Hardware | Status | Job | Notes |
|---|---|---|---|---|---|
| B0 | (none) selector-only F1, all pick sets | CPU | done | 69321-69323 (v2) | primary result; see B0 summary below |
| B1 | Qwen2.5-VL-7B-Instruct @cc59489 (baseline) | 1× A100 40 GB | running | 69385 rf-v2, 69386 rf-b, 69387 mtg | all 7 pick sets, P0 |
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
| C1 | Qwen2.5-VL-7B | **done** | build 69576; run 71154 → score 71155 (2 GPUs) | long (36 q) + medium (126 q); conditions U, V_local, A_cue T00/T11, AV_v2 T00/T11 |
| C2 | Qwen3-VL-8B | **done** | run 71156 (2 GPUs) → score 71364 | 0 errors on all 162 q; see result below |
| C3 | Qwen3-VL-30B-A3B bf16 | **done, compromised** | run 71220 → score 71426 | long: OOM at ≥644 frames; medium: 21–30 answers not a bare letter |
| C4 | InternVL3.5-8B | **dropped (OOM)** | run 71158 (cancelled by Burst at 30 min) → score 71159 | infeasible at this frame count; see note |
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

## Job log (Dec 9 morning)

- Prep shards 68959/68961/68964/68966 were held after "user env retrieval failed" and could not be released; resubmitted as 69000/69002/69004/69006 (cues 69001/69003/69005/69007).
- 68972 (mtg-test s0) failed at once: the MTG annotation check raced with another shard writing validation.jsonl. Resubmitted as 69008 (cues 69009).
- rf-train-tune s0 (68963): 92/93 clips; bI5U5Jdpegbr returns 403 at the source and is dropped by sweep_available_splits (recorded as missing).
- Smoke selection 68976 reproduced dev U 0.340 / A_cue 0.505 / AV_v2 0.518. Smoke generation for the new models was resubmitted after their weights finished downloading (68975): 69010 qwen3_8b, 69011 internvl35_8b, 69012 qwen3_30b; 68977 qwen25_7b still running.
- Dev-10 timing sweep (68981, descriptive only, 10 clips): best A_cue T11 (delay 1 s) 0.525; best AV_v2 T07 0.531; AV_pf adds nothing over A_cue at λ ≤ 1. Not used for decisions.
- Video-MME medium download 68982: 34/42 verified, 8 ranged-transfer failures; resumed as 69033 and caching re-chained (afterany; missing videos are recorded by sweep_available_splits). 69012 (qwen3_30b smoke) hit NODE_FAIL and was requeued by Slurm.
- Stage A timing sweeps queued behind the cue jobs: 69161 rf-val-tune (after 69001), 69162 rf-train-tune (after 69005), 69163 mtg-tune (after 68971) → `reports/sweep/timing-<name>.json`. Burst Jupyter channels died twice (HTTP 500 after 45-60 min); the watcher now relaunches them.
- 69000/69002 (rf-val-tune, rf-testv2, single shard) held again with "user env retrieval failed"; cancelled with their dependents and resubmitted as 2 shards each: rf-val-tune 69187/69188 → cues 69189 → Stage A 69190; rf-testv2 69191/69192 → cues 69193. vmme-medium shard 1 done (14/14 videos). Smoke jobs 68977/69010/69011 hit NODE_FAIL and were requeued by Slurm.
- Video-MME long recached with our pipeline for consistency (VAD 6.2.3): download 69213 → prep 69214-69217 → cues 69218 (`cache/sweep/vmme-long-bridge`). Team caches lack source MP4s, so videos are re-fetched via `configs/video_mme_long_members.json`.
- Rule fix: A_cue picks only audio-only timings (T00-T24); visual retimings are the AV_pf family.
- Long download 69213: 5/12 verified (range-transfer errors). Retried as 69226 (5 tries in one job) → second prep pass 69227-69230 (after the download and the first pass) → cues 69231. First-pass shards rf-train-tune-0, mtg-tune-0, rf-train-testB-0 completed; cues mtg-tune running.

### Stage A result: MTG-AD tuning (69163; 93/100 videos; `reports/sweep/stageA-mtg.md`)

Missing: 6 videos not in the transfer copy (1pOGEqW2gNs, S8dDBKVn5y0, coGOr5-6hj8, Y6SJ5Bzj7DA, m1pNjyJ_Ids, rlg5n9UWBG0), 1 ASR failure (NtUjRbnMziM, "VAD interval outside audio").

| selector | T00 | chosen | chosen F1 | Δ vs T00 [95% CI] | CV tuned | CV T00 |
|---|---|---|---|---|---|---|
| A_cue | 0.432 | T11 | 0.455 | +0.023 [+0.012, +0.035] | 0.455 | 0.432 |
| AV_v2 | 0.468 | T11 | 0.489 | +0.020 [+0.010, +0.031] | 0.489 | 0.468 |
| AV_pf0 | 0.432 | T11 | 0.455 | +0.023 [+0.012, +0.035] | 0.455 | 0.432 |
| AV_pf0.25 | 0.431 | T11 | 0.454 | +0.024 [+0.013, +0.036] | 0.454 | 0.431 |
| AV_pf0.5 | 0.419 | T11 | 0.446 | +0.027 [+0.014, +0.042] | 0.446 | 0.419 |
| AV_pf1 | 0.408 | T11 | 0.437 | +0.029 [+0.016, +0.044] | 0.437 | 0.408 |

All 5 CV folds pick T11 (1 s delay) for every selector. AV_v2 leads A_cue by 0.034 at both timings; the pause-visual bonus (λ > 0) lowers F1.

### Stage A result: REFRAMED train tuning (69162; 183/186 clips, 92 movies; `reports/sweep/stageA-rf-train.md`)

Missing: bI5U5Jdpegbr (source 403), IwjGXASRbVHT, jjRceKpv6f6w (incomplete features).

| selector | T00 | chosen | chosen F1 | Δ vs T00 [95% CI] | CV tuned | CV T00 | fold picks |
|---|---|---|---|---|---|---|---|
| A_cue | 0.440 | T07 | 0.452 | +0.012 [+0.006, +0.020] | 0.451 | 0.440 | T07 ×4, T11 |
| AV_v2 | 0.464 | T11 | 0.474 | +0.009 [−0.001, +0.020] | 0.464 | 0.464 | T04 T11 T00 T11 T11 |
| AV_pf0 | 0.440 | T07 | 0.452 | +0.012 [+0.006, +0.020] | 0.451 | 0.440 | |
| AV_pf0.25 | 0.439 | T11 | 0.456 | +0.016 [+0.005, +0.028] | 0.456 | 0.439 | T11 ×5 |
| AV_pf0.5 | 0.435 | T11 | 0.453 | +0.018 [+0.007, +0.028] | 0.453 | 0.435 | T11 ×5 |
| AV_pf1 | 0.431 | T11 | 0.448 | +0.017 [+0.008, +0.027] | 0.448 | 0.431 | T11 ×5 |

### A3 (AV_v2 weight grid; 69240 mtg, 69241 rf-train)

Preset weights (vn 0.5, memory_blend 0.25) are best on MTG (T11 0.489) and within 0.002 of the best on
REFRAMED train (vn 0.5 / blend 0 at T11: 0.476 vs 0.474). No weight change is supported; A3 keeps the preset.
- Smoke 69010 (qwen3_8b) failed: offline repo-ID lookup (pinned downloads leave no refs/main). Configs now load pinned snapshot paths; 69011/69012 cancelled; resubmitted as 69271 qwen3_8b, 69272 internvl35_8b, 69273 qwen3_30b. Done since: mtg-test s0, rf-val-tune s1, cues rf-testv2, vmme-long shards 2-3.

### Stage A result: REFRAMED validation tuning (69190; 83/84 clips, 10 movies; `reports/sweep/stageA-rf-val.md`)

| selector | T00 | chosen | chosen F1 | Δ vs T00 [95% CI] | CV tuned | CV T00 |
|---|---|---|---|---|---|---|
| A_cue | 0.447 | T11 | 0.458 | +0.011 [−0.002, +0.024] | 0.446 | 0.447 |
| AV_v2 | 0.444 | T11 | 0.459 | +0.015 [−0.000, +0.033] | 0.459 | 0.444 |
| AV_pf0.25 | 0.445 | T07 | 0.451 | +0.006 [+0.003, +0.008] | 0.445 | 0.445 |

On these 10 movies AV_v2 does not beat A_cue (0.444 vs 0.447 at T00).

### Pooled decision (REFRAMED val+train merged, 266 clips / 102 movies, weighted equally with MTG-AD 93; `reports/sweep/stageA-pooled.md`)

| selector | T00 | chosen | pooled F1 | Δ REFRAMED | Δ MTG-AD | runner-up |
|---|---|---|---|---|---|---|
| A_cue | 0.437 | T11 | 0.456 | +0.014 | +0.023 | T07 0.447 |
| AV_v2 | 0.463 | T11 | 0.479 | +0.011 | +0.020 | T07 0.468 |
| AV_pf0.25 | 0.436 | T11 | 0.455 | +0.014 | +0.024 | T07 0.442 |
| AV_pf1 | 0.420 | T11 | 0.442 | +0.014 | +0.029 | T07 0.427 |

A3 pooled: preset weights at T11 (0.479) beat every grid point (next vn 0.5/blend 0 and vn 1/blend 0, 0.476). Kept.
A5 dropped: AV_pf never beats AV_v2 and at best ties A_cue, so a further bonus on it is not worth a test slot.

### A6 freeze: `sweep-frozen-v1`

Pick sets: **U, O, A_cue_T00, A_cue_T11, AV_v2_T00, AV_v2_T11, AV_pf_T11 (λ 0.25)**. Configs
`configs/experiments/sweep_test_{rf_v2,rf_b,mtg}.toml`; each spec was checked equal to the swept variant.
Predeclared contrasts on the test sets (movie-clustered bootstrap): AV_v2_T11 − A_cue_T11 (main),
A_cue_T11 − A_cue_T00, AV_v2_T11 − AV_v2_T00, AV_pf_T11 − A_cue_T11.

### B0 result: REFRAMED test-v2 (v2 run 69321 on fixed code; v1 69287 identical except AV_pf; 61/61 clips, 10 movies; `reports/sweep/B0-rf-v2.md`)

| pick set | macro F1 |
|---|---|
| U | 0.324 |
| A_cue_T00 | 0.454 |
| A_cue_T11 | 0.477 |
| AV_v2_T00 | 0.458 |
| AV_v2_T11 | 0.477 |
| AV_pf_T11 | 0.463 |
| O (oracle) | 0.845 |

| contrast | Δ F1 | 95% CI (movie-clustered) | wins/losses | Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| AV_v2_T11 − A_cue_T11 (main) | +0.000 | [−0.024, +0.025] | 18/17 | 0.857 | 0.857 |
| A_cue_T11 − A_cue_T00 | +0.023 | [+0.010, +0.036] | 15/6 | 0.026 | 0.078 |
| AV_v2_T11 − AV_v2_T00 | +0.019 | [+0.003, +0.037] | 17/4 | 0.011 | 0.045 |
| AV_pf_T11 − A_cue_T11 | −0.014 | [−0.030, −0.000] | 12/21 | 0.158 | 0.316 |

**Bug found in B0 (fixed in 90b1937):** `spec_uses_visual` ignored `pause_visual_weight` and visual retime modes, so
`run_experiment.py` loaded no visual features for AV_pf and it collapsed to A_cue (identical picks on 61/61 clips).
The timing sweep always loads vision, so Stage A is unaffected; A_cue and AV_v2 test runs are unaffected
(delay retiming uses no vision; AV_v2 already loaded it). The frozen AV_pf_T11 spec is rerun unchanged on
each test set (69299 rf-v2, 69300 rf-b, 69301 mtg); the buggy files are kept under `selections/_bug-spec-uses-visual/`.
- AV_pf reruns 69299-69301 could not write into the v1 experiment dirs (guard: output-determining code changed). Test and smoke experiments renamed to `_v2` (a14fb07) and rerun in full on fixed code: B0v2 69321 rf-v2, 69322 rf-b, 69323 mtg; smoke selection 69324 → generation 69325 qwen25_7b, 69326 qwen3_8b, 69327 internvl35_8b, 69328 qwen3_30b. v1 A_cue/AV_v2 numbers must reproduce in v2.

### B0 result: MTG-AD test (v2 run 69323; 99/101 videos scored by every selector; `reports/sweep/B0-mtg.md`)

2 videos lack VAD/visual caches (not run for the audio and AV selectors; recorded in `not_run`).

| pick set | macro F1 |
|---|---|
| U | 0.210 |
| A_cue_T00 | 0.424 |
| A_cue_T11 | 0.450 |
| AV_v2_T00 | 0.473 |
| AV_v2_T11 | **0.483** |
| AV_pf_T11 | 0.429 |
| O (oracle) | 0.877 |

| contrast | Δ F1 | 95% CI (by video) | wins/losses | Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| AV_v2_T11 − A_cue_T11 (main) | **+0.034** | [+0.014, +0.054] | 51/24 | 0.003 | **0.009** |
| A_cue_T11 − A_cue_T00 | +0.025 | [+0.011, +0.040] | 27/11 | 0.0008 | **0.003** |
| AV_v2_T11 − AV_v2_T00 | +0.011 | [−0.000, +0.022] | 27/16 | 0.122 | 0.122 |
| AV_pf_T11 − A_cue_T11 | −0.021 | [−0.034, −0.009] | 18/43 | 0.006 | 0.011 |

### Smoke (dev 10, v2): Qwen2.5-VL-7B (69325) generated F1: U 0.216, A_cue 0.487, AV_v2 0.520. Others running.

### B0 result: REFRAMED Test B (v2 run 69322; 174/186 clips scored by every selector, 90 movies; `reports/sweep/B0-rf-b.md`)

12 clips lack VAD/visual caches (not run for audio/AV selectors).

| pick set | macro F1 |
|---|---|
| U | 0.306 |
| A_cue_T00 | 0.442 |
| A_cue_T11 | 0.454 |
| AV_v2_T00 | 0.460 |
| AV_v2_T11 | **0.470** |
| AV_pf_T11 | 0.423 |
| O (oracle) | 0.916 |

| contrast | Δ F1 | 95% CI (movie-clustered) | wins/losses | Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| AV_v2_T11 − A_cue_T11 (main) | +0.016 | [+0.000, +0.033] | 61/41 | 0.058 | 0.116 |
| A_cue_T11 − A_cue_T00 | +0.012 | [+0.000, +0.023] | 47/18 | 0.030 | 0.090 |
| AV_v2_T11 − AV_v2_T00 | +0.010 | [−0.001, +0.020] | 45/23 | 0.091 | 0.116 |
| AV_pf_T11 − A_cue_T11 | −0.031 | [−0.043, −0.018] | 22/72 | 1.5e-5 | 6.1e-5 |

### B0 summary across the three test sets

| contrast | test-v2 (61) | Test B (174) | MTG-AD test (99) |
|---|---|---|---|
| AV_v2_T11 − A_cue_T11 | +0.000 | +0.016 (borderline) | **+0.034** (Holm 0.009) |
| A_cue_T11 − A_cue_T00 | +0.023 (CI > 0) | +0.012 (borderline) | **+0.025** (Holm 0.003) |
| AV_v2_T11 − AV_v2_T00 | +0.019 (Holm 0.045) | +0.010 | +0.011 |
| AV_pf_T11 − A_cue_T11 | −0.014 | −0.031 | −0.021 |

The 1 s delay helps both selectors on all three sets (same sign everywhere). AV_v2 ≥ A_cue on all three,
clearly on MTG-AD. Pause-first AV is worse than A_cue everywhere.
- Video-MME long recached and bridged (12/12, cues 69231). Stage C driver `hpc/slurm/sr_sweep_qa.sh` (3c0f83e): AV_pf left out of QA (dropped after B0).
- 11:54 EST: Burst OOD login expired (watcher exit 3). In flight: B1 69385-69387, C 69576→69577→69578, smoke 69326-69328. Next on resume: read smoke results → submit B2-B4 and C2-C4; score B1 (generated F1) and C1.

### B1 result: Qwen2.5-VL-7B on REFRAMED test-v2 (69385; 764 moments per pick set)

| pick set | generated F1 | errors | over word budget | hit token limit |
|---|---|---|---|---|
| U | 0.286 | 80 | | |
| A_cue_T00 | **0.439** | 31 | 24 | 7 |
| A_cue_T11 | 0.429 | 50 | 43 | 7 |
| AV_v2_T00 | 0.432 | 43 | 32 | 11 |
| AV_v2_T11 | 0.427 | 59 | 49 | 10 |
| AV_pf_T11 | 0.413 | 45 | | |
| O (oracle) | 0.662 | 53 | | |

**Trade-off:** the 1 s delay improves selector-only F1 (B0) but shortens the time to the next speech, so the
word limit is smaller and Qwen2.5 overruns it more often (over-budget A_cue 24 → 43, AV_v2 32 → 49). With
`word_limit_policy = "flag"` an over-budget description counts as an error, so generated F1 falls slightly at
T11. Report both numbers; a model that respects the limit (or truncation, as in caption QA) would keep the B0 gain.

### Smoke: Qwen3-VL-8B (69326) dev generated F1: U 0.252, A_cue 0.484, AV_v2 0.525 (passes). B2/C2 submitted.

- After the login: Stage C build 69576 failed (no pyarrow in the shared env); driver now uses a private overlay (96765ef). Resubmitted: build 69899 → C1 run 69900 → score 69901. B2 Qwen3-VL-8B: 69902 rf-v2, 69903 rf-b, 69904 mtg; C2 run 69905 → score 69906.
- Stage C inputs built (69899): long 6 conditions × 36 questions / 12 videos, medium 6 × 126 / 42 videos → `outputs/sweep-qa/{long,medium}/inputs`. C1 (69900) and C2 (69905) running.

### B1 result: Qwen2.5-VL-7B on MTG-AD test (69387; 1712 moments, 99 of 101 videos have moments)

| pick set | generated F1 [95% CI] | errors | over word budget |
|---|---|---|---|
| U | 0.205 [0.181, 0.230] | 167 | 82 |
| A_cue_T00 | 0.403 [0.372, 0.435] | 129 | 35 |
| A_cue_T11 | 0.426 [0.393, 0.459] | 166 | 73 |
| AV_v2_T00 | 0.453 [0.418, 0.486] | 126 | 39 |
| AV_v2_T11 | **0.460** [0.425, 0.493] | 165 | 78 |
| AV_pf_T11 | 0.409 [0.379, 0.439] | 137 | 59 |
| O (oracle) | 0.744 [0.702, 0.783] | 119 | 38 |

On MTG-AD the B0 picture carries through generation: AV_v2 beats A_cue at both timings (+0.050 at T00,
+0.034 at T11), and the 1 s delay still helps both despite roughly doubling over-budget captions
(A_cue 35 → 73, AV_v2 39 → 78). Unlike test-v2, the placement gain here outweighs the budget loss.
Status "incomplete" only reflects the 2 videos with no prepared moments (7C5bhTWdZec, Hnn8ytpOBGM), same as B0.

- 18:50 EST: 30B smoke 69328 requeued 57 times since 14:21. Each try gets a c24m170-a100-2 node for about 8 min
  (CONFIGURING), never writes logs/sr-stage-69328.out, then is requeued. Node provisioning, not our code.
  Put on hold (`scontrol requeuehold`) to stop spending node time; release with `scontrol release 69328`.
  The 1-GPU queue is slow because our fair share is 0.020 (all 7 GPU jobs pending on Priority).

- 20:20 EST: **Burst A100 node start-up is failing for everyone, not just us.** Since about 17:40 EST every new
  A100 cloud node sits in POWERING_UP/NOT_RESPONDING for about 10 min and then ends in NODE_FAIL, and the job is requeued.
  Our 7 GPU jobs (B1 rf-b, B2 x3, C1, C2, InternVL smoke) have each restarted about 23 times; partition-wide, 151 jobs are
  CONFIGURING and only 21 nodes are up (19 of them started before the outage). This corrects the earlier
  "Priority/fair share" explanation: the jobs do get nodes, but the nodes never boot. Jobs left queued so they start
  as soon as provisioning recovers; the 30B (69328) stays on hold per Rishabh.

### Smoke: InternVL3.5-8B (69327) dev generated F1: U 0.217, A_cue 0.450, AV_v2 0.477 (passes)

Captions read well (e.g. "Explosions and fires erupt near a cave as vehicles are destroyed."). The "MISSING
pooler.dense" warning in its log comes from roberta-large inside BERTScore, not from InternVL. It ran during the node
outage, so some A100 nodes do boot. Submitted B4: 70812 rf-v2, 70813 rf-b, 70814 mtg; C4 run 70815 → score 70816.
- 22:07 EST: watcher exited at 21:18 on a local network drop; restarted. Still pending: B1 rf-b, B2 x3, C1, C2. 30B held.

- 22:45 EST: **Other GPU types checked: not an option for this course account.** Our runs peak at ~17.9 GB GPU memory
  (gpu-69387/69326/69327.csv), so a 24 GB L4 would fit. But a `sbatch --test-only` dry run with
  `--account=csci_ga_2271-2026fa` is accepted only on `c12m85-a100-1` and `c24m170-a100-2`. Everything else
  (`g2-standard-*` L4, `g4-standard-48` RTX 6000, V100, T4, `a100-4-std`) is refused by NYU's submit check
  ("please validate account ... or partition"), although Slurm itself lists AllowAccounts=ALL. Using L4s would need
  NYU HPC to enable those partitions for the course.

- 00:25 EST Dec 10: A100 nodes are booting again, a few at a time. Running for real: B2 mtg 69904 (58 min,
  generating), B2 rf-v2 69902, B4 rf-v2 70812. The rest still hit NODE_FAIL at about 10 min and are requeued automatically.

- 00:55 EST: **C2 (69905) ran out of GPU memory.** Qwen3-VL-8B hit CUDA OOM on 4 long-video questions (616-1..3, 864-1;
  880 and 804 frames at max_side 224, ~34 GB allocated on the 40 GB A100). Long inputs carry 500–1012 frames per
  question (U/V_local most), so OOMs would hit those conditions most, and the scorer counts errors as wrong, so
  they would bias the comparison. Fix without protocol change (5b5ae1c): QA moved to the 2-GPU A100 partition
  (`device_map=auto` splits the model), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, driver continues past files
  with errors. The runner resumes, so C2 keeps its 33 finished answers. Resubmitted: C1 qwen25 71154→71155,
  C2 qwen3_8b 71156→71157, C4 internvl35_8b 71158→71159 (score afterany; check status_counts for errors).

- 01:45 EST: **30B queued** (Rishabh). Weights verified on Burst (13 shards, 62.1 GB; `du` under-reports on /scratch).
  `scontrol release`/`update` are refused on Burst, so the smoke was resubmitted: 71215 (replaces held 69328), and B3/C3
  chained afterok:71215 on c24m170-a100-2 (2× A100, 80G): B3 71217 rf-v2, 71218 rf-b, 71219 mtg (20 h);
  C3 run 71220 → score 71221. Risk: 62 GB of weights leave ~18 GB for 500–1012 frames on long QA, so C3 long may OOM;
  the driver now continues, so medium still completes and errors are reported. (71210–71214 cancelled: stale dependency.)
- Earlier QA fix confirmed: C2 (71156, 2 GPUs) retried 616-1..3 and 864-1, all succeeded.

- 03:05 EST Dec 10: **C2 score job 71157 failed** on two driver bugs (not model problems): the score loop globbed
  the runner's `*.attempts.jsonl` side files, and the scorer hard-coded split `long-heldout`. Fixed in ef9c451
  (`--split <subset>-heldout`, skip side files and already-scored files); rescored as 71364. Pending score jobs
  71155/71159/71221 read the fixed script when they start.

### C2 result: Qwen3-VL-8B Video-MME QA (run 71156, score 71364; 0 errors, 0 invalid, all questions answered)

| condition | long (36 q) | medium (126 q) | pooled (162 q) |
|---|---|---|---|
| U | 23 (0.639) | 88 (0.698) | 111 (0.685) |
| V_local | 19 (0.528) | 82 (0.651) | 101 (0.623) |
| A_cue_T00 | 22 (0.611) | 84 (0.667) | 106 (0.654) |
| A_cue_T11 | 23 (0.639) | 84 (0.667) | 107 (0.660) |
| AV_v2_T00 | 24 (0.667) | 82 (0.651) | 106 (0.654) |
| AV_v2_T11 | 23 (0.639) | 83 (0.659) | 106 (0.654) |

Reading: AV_v2 and A_cue are within one question of each other pooled; uniform sampling is best (+5 questions over
A_cue_T11), V_local worst. With 162 questions one question is 0.6 pt and the binomial SE is ~3.7 pt, so none of
these gaps is significant. For QA, gap-based selection does not beat uniform coverage with this model; QA rewards
coverage of the whole video, while our selectors target speech-free gaps for describing.

### Smoke: Qwen3-VL-30B-A3B (71215, 2× A100, 40 min) dev generated F1: U 0.208, A_cue 0.468, AV_v2 0.468 (passes)

Weights loaded in 6 min on 2 GPUs. AV_v2 ties A_cue on the 10 dev clips. B3 (71217–71219) and C3 (71220) released by
the dependency and are starting up.

- 03:40 EST Dec 10: **B3 mtg 71219 cancelled by Slurm** (`CANCELLED by 0`, reason `AssocGrpGRESMinutes`). Our user
  association has a GPU budget of 18,000 GPU-min (300 GPU-h); used 3,195. Slurm also reserves each running job's full
  time limit × GPUs (~14,500 GPU-min with everything running), so a 20 h × 2-GPU job could not fit and was dropped
  after a NODE_FAIL. Real budget is fine (~247 GPU-h left). Resubmitted as **71382** with a 16 h limit and no
  dependency (smoke already passed); it waits until running jobs end and free their reservation.
  Lesson: keep time limits near real run times (B1 mtg took 4.6 h) so reservations do not block the queue.

### B2 result: Qwen3-VL-8B on REFRAMED test-v2 (69902, 3 h 38 m; 61 clips)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.281 | 63 | 42 | 21 |
| A_cue_T00 | 0.454 | 37 | 9 | 28 |
| A_cue_T11 | **0.476** | 46 | 21 | 25 |
| AV_v2_T00 | 0.451 | 35 | 8 | 27 |
| AV_v2_T11 | 0.472 | 50 | 25 | 25 |
| AV_pf_T11 | 0.456 | 47 | 20 | 27 |
| O | 0.705 | 46 | 31 | 15 |

Reading: AV_v2 and A_cue tie again on test-v2 (−0.004 at T11, −0.003 at T00), matching B0 (+0.000) and B1.
Unlike Qwen2.5, Qwen3-8B keeps to the word budget far better (A_cue_T11 over budget 21 vs 43), so the 1 s delay
now **helps** end to end (A_cue +0.022, AV_v2 +0.021) instead of cancelling out. U and O status `incomplete`
(2–5 clips have no moments for those pick sets), as in B1.

- 04:05 EST Dec 10: **C4 (InternVL3.5-8B Video-MME QA) dropped.** Long AV_v2_T00: 29/36 questions CUDA OOM even on
  2× A100 (vision tower and activations sit on GPU 0; allocations of 5–15 GiB). Only questions with ≤ 76 frames
  succeeded. InternVL tiles each frame to 448 px (~256 tokens) where Qwen at max_side 224 uses ~64, so the
  same inputs are ~4× longer. Frame counts: long median 644 (max 880), medium median 116 (max 292), so most of
  medium would OOM too. Running it would need a per-model frame cap, which breaks comparability with C1–C3, so it is
  not resubmitted. The job itself was also cancelled by Burst (`CANCELLED by 0`) at 30 min. Burst does the same to our
  Jupyter sessions, so it looks like a node loss, not our code.

### B4 result: InternVL3.5-8B on REFRAMED test-v2 (70812, 4 h 12 m; 61 clips)

| pick set | generated F1 | errors | over word budget |
|---|---|---|---|
| U | 0.275 | 99 | 99 |
| A_cue_T00 | 0.420 | 61 | 59 |
| A_cue_T11 | 0.433 | 88 | 87 |
| AV_v2_T00 | 0.423 | 68 | 63 |
| AV_v2_T11 | **0.438** | 87 | 83 |
| AV_pf_T11 | 0.425 | 77 | 73 |
| O | 0.634 | 72 | 72 |

Reading: AV_v2 edges A_cue (+0.004 at T11, +0.003 at T00), a tie in practice, as with every other model on test-v2.
The 1 s delay helps both (+0.013/+0.015). InternVL writes longer than the budget far more often than Qwen3-8B
(A_cue_T11 87 over budget vs 21), so its F1 is lower overall; errors here are almost all over-budget, not failures.

### C1 result: Qwen2.5-VL-7B Video-MME QA (run 71154, score 71155; 0 errors, 0 invalid on all 162 q)

Slurm marks the run FAILED (exit 2, after 6 NODE_FAIL requeues), but all 12 prediction files are complete and
score with no errors, so the numbers stand.

| condition | long (36 q) | medium (126 q) | pooled (162 q) |
|---|---|---|---|
| U | 16 (0.444) | 83 (0.659) | 99 (0.611) |
| V_local | 16 (0.444) | 78 (0.619) | 94 (0.580) |
| A_cue_T00 | 20 (0.556) | 76 (0.603) | 96 (0.593) |
| A_cue_T11 | 19 (0.528) | 76 (0.603) | 95 (0.586) |
| AV_v2_T00 | 18 (0.500) | 73 (0.579) | 91 (0.562) |
| AV_v2_T11 | 18 (0.500) | 72 (0.571) | 90 (0.556) |

Reading: same picture as C2. Uniform is best pooled; A_cue is 4–5 questions above AV_v2; all within noise
(SE ~3.8 pt). On long videos alone the gap-based selectors beat uniform (A_cue 0.556 vs U 0.444), on medium uniform wins.

### C3 result: Qwen3-VL-30B-A3B Video-MME QA (run 71220, score 71426): **not comparable**

| condition | long correct / errors / invalid | medium correct / errors / invalid | pooled correct |
|---|---|---|---|
| U | 5 / 24 / 1 | 69 / 2 / 29 | 74 (0.457) |
| V_local | 6 / 24 / 1 | 68 / 2 / 30 | 74 (0.457) |
| A_cue_T00 | 15 / 9 / 3 | 66 / 0 / 21 | 81 (0.500) |
| A_cue_T11 | 15 / 9 / 3 | 63 / 0 / 24 | 78 (0.481) |
| AV_v2_T00 | 16 / 9 / 3 | 69 / 1 / 26 | 85 (0.525) |
| AV_v2_T11 | 16 / 9 / 3 | 66 / 1 / 25 | 82 (0.506) |

Two problems make these unusable as a comparison: (1) long questions with ≥644 frames run out of memory (the 62 GB of
weights leave ~18 GB), which hits U/V_local hardest (24 errors vs 9); (2) the 30B answers with the letter plus option
text ("B. Seven.") and the strict parser counts 21–30 of those per medium file as wrong. Not rescored with a lenient
parser: C1/C2 used the strict one (0 invalid) and only the evaluator reads answer labels. Possible later fix: a
leading-letter parse applied to all models, reported as a separate table.

### B2 result: Qwen3-VL-8B on MTG-AD test (69904, 7 h 26 m; 99 of 101 videos have moments)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.212 | 109 | 63 | 46 |
| A_cue_T00 | 0.409 | 57 | 18 | 39 |
| A_cue_T11 | 0.435 | 88 | 51 | 37 |
| AV_v2_T00 | 0.456 | 66 | 19 | 47 |
| AV_v2_T11 | **0.467** | 96 | 52 | 44 |
| AV_pf_T11 | 0.414 | 70 | 37 | 33 |
| O | 0.764 | 73 | 27 | 46 |

Reading: **AV_v2 beats A_cue on MTG-AD with a second model**: +0.048 at T00, +0.033 at T11 (B1 Qwen2.5: +0.050,
+0.034; B0 selection-only: +0.034). The 1 s delay helps both again. AV_pf is again below A_cue. Status `incomplete`
for the same 2 videos with no prepared moments, as in B1.

- 07:10 EST Dec 10: B2 rf-b 69903 cancelled by Burst (`CANCELLED by 0`) before it ever generated anything; resubmitted
  as **71455** (14 h, 1 GPU). Running: B1 rf-b 69386, B4 rf-b 70813, B4 mtg 70814, B3 mtg 71382, B3 rf-v2 71217 and
  B3 rf-b 71218 (both restarted after node failures).

### B1 result: Qwen2.5-VL-7B on REFRAMED Test B (69386, 5 h 20 m on its final attempt)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.249 | 219 | 159 | 60 |
| A_cue_T00 | 0.407 | 136 | 76 | 60 |
| A_cue_T11 | 0.417 | 205 | 141 | 64 |
| AV_v2_T00 | 0.423 | 135 | 75 | 60 |
| AV_v2_T11 | **0.430** | 206 | 142 | 64 |
| AV_pf_T11 | 0.391 | 177 | 119 | 58 |
| O | 0.708 | 139 | 84 | 55 |

Reading: AV_v2 is ahead of A_cue on Test B end to end: +0.016 at T00, +0.013 at T11, the same size as the B0
selection-only gap (+0.016, CI [0.000, 0.033]). The 1 s delay helps both a little (+0.01) even though Qwen2.5's
over-budget captions nearly double (76 → 141). AV_pf is again below A_cue. Status `incomplete` because over-budget
and unknown captions count as errors (word_limit_policy flag), same as the other runs.

### B4 result: InternVL3.5-8B on MTG-AD test (70814, 9 h 27 m)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.212 | 123 | 110 | 13 |
| A_cue_T00 | 0.410 | 98 | 87 | 11 |
| A_cue_T11 | 0.429 | 124 | 113 | 11 |
| AV_v2_T00 | 0.456 | 103 | 94 | 9 |
| AV_v2_T11 | **0.461** | 133 | 125 | 8 |
| AV_pf_T11 | 0.409 | 112 | 104 | 8 |
| O | 0.750 | 86 | 80 | 6 |

Reading: **AV_v2 beats A_cue on MTG-AD with a third model, the first non-Qwen one**: +0.046 at T00, +0.032 at T11
(Qwen2.5 +0.050/+0.034, Qwen3-8B +0.048/+0.033, B0 selection-only +0.034). The MTG-AD gain is now consistent across
three caption models. InternVL overruns the word budget more than the Qwen models, which lowers every row equally.
AV_pf is again below A_cue.

### B4 result: InternVL3.5-8B on REFRAMED Test B (70813, 11 h 34 m)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.248 | 228 | 223 | 5 |
| A_cue_T00 | 0.387 | 199 | 191 | 8 |
| A_cue_T11 | 0.401 | 240 | 233 | 7 |
| AV_v2_T00 | 0.408 | 218 | 204 | 14 |
| AV_v2_T11 | **0.416** | 259 | 248 | 11 |
| AV_pf_T11 | 0.378 | 213 | 204 | 9 |
| O | 0.675 | 181 | 168 | 13 |

Reading: AV_v2 ahead of A_cue on Test B with a second model: +0.021 at T00, +0.015 at T11 (Qwen2.5 +0.016/+0.013;
B0 selection-only +0.016). The 1 s delay helps both (+0.01). InternVL's many over-budget captions lower every row.
AV_pf is again below A_cue.

### B3 result: Qwen3-VL-30B-A3B on REFRAMED test-v2 (71217, 8 h 19 m, 2 GPUs)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.266 | 114 | 98 | 16 |
| A_cue_T00 | 0.434 | 85 | 63 | 22 |
| A_cue_T11 | 0.415 | 111 | 89 | 22 |
| AV_v2_T00 | 0.433 | 99 | 74 | 25 |
| AV_v2_T11 | 0.422 | 123 | 98 | 25 |
| AV_pf_T11 | 0.402 | 108 | 86 | 22 |
| O | 0.631 | 90 | 80 | 10 |

Reading: test-v2 is a tie again (T00 0.433 vs 0.434; T11 AV +0.006), the same as every other model on this set. Unlike
Qwen3-8B, the 30B writes longer captions (89 over budget for A_cue_T11 vs Qwen3-8B's 21), so the 1 s delay *hurts* it
(-0.019 for A_cue, -0.011 for AV). Bigger model, not better here: A_cue_T00 0.434 vs Qwen3-8B 0.454.

- 17:45 EST Dec 10: B3 mtg 71382 runs ~3 h per pick set on MTG-AD (5 of 7 started after 13.5 h), so it will hit its
  16 h limit before AV_v2_T11 and AV_pf_T11. Queued continuation **72261** (`afterany:71382`, 9 h, 2 GPUs; generation
  resumes from the saved JSONL, then evaluates all 7). GPU-minutes used: 8,821 of 18,000.

### B2 result: Qwen3-VL-8B on REFRAMED Test B (71455, 9 h 45 m)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.261 | 170 | 102 | 68 |
| A_cue_T00 | 0.410 | 106 | 33 | 73 |
| A_cue_T11 | 0.419 | 148 | 73 | 75 |
| AV_v2_T00 | 0.425 | 97 | 27 | 70 |
| AV_v2_T11 | **0.431** | 143 | 70 | 73 |
| AV_pf_T11 | 0.391 | 132 | 61 | 71 |
| O | 0.719 | 114 | 50 | 64 |

Reading: AV_v2 ahead of A_cue on Test B with a third model: +0.015 at T00, +0.013 at T11 (Qwen2.5 +0.016/+0.013,
InternVL +0.021/+0.015, B0 selection-only +0.016). B2 (Qwen3-8B) is now complete on all three test sets.

- 03:20 EST Dec 11: B3 mtg 71382 hit its 16 h limit (TIMEOUT) with 6 of 7 pick-set files written; continuation
  **72261** started on schedule and resumes from them. B3 rf-b 71218 still pending (2-GPU nodes failing to boot).

### B3 result: Qwen3-VL-30B-A3B on MTG-AD test (71382 TIMEOUT at 16 h, then 72261 COMPLETED, 5 h 06 m, 2 GPUs)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.189 | 263 | 118 | 145 |
| A_cue_T00 | 0.385 | 277 | 125 | 152 |
| A_cue_T11 | 0.411 | 306 | 152 | 154 |
| AV_v2_T00 | 0.426 | 280 | 125 | 155 |
| AV_v2_T11 | **0.435** | 308 | 155 | 153 |
| AV_pf_T11 | 0.387 | 288 | 131 | 157 |
| O | 0.690 | 236 | 90 | 146 |

Reading: AV_v2 is ahead of A_cue on MTG-AD with a fourth model: +0.041 at T00 (95% CI [+0.021, +0.062], Wilcoxon
p = 0.0001) and +0.024 at T11 ([+0.005, +0.044], p = 0.011). Bootstrap by video over all 101 videos; p-values are
unadjusted and these generated-F1 contrasts were computed after the fact (Dec 20), not predeclared.

### B3 result: Qwen3-VL-30B-A3B on REFRAMED Test B (71218, TIMEOUT at 20 h; 6 of 7 pick sets complete)

| pick set | generated F1 | errors | over word budget | unknown (token/backend) |
|---|---|---|---|---|
| U | 0.245 | 321 | 232 | 89 |
| A_cue_T00 | 0.392 | 299 | 183 | 116 |
| A_cue_T11 | 0.398 | 365 | 255 | 110 |
| AV_v2_T00 | 0.406 | 286 | 184 | 102 |
| AV_v2_T11 | **0.412** | 354 | 250 | 104 |
| AV_pf_T11 | not scored (133 moments generated before the timeout) | | | |
| O | 0.652 | 285 | 184 | 101 |

Reading: same direction as the other three models, not significant: AV_v2 - A_cue +0.015 at T00 ([-0.002, +0.032],
p = 0.096) and +0.014 at T11 ([-0.000, +0.029], p = 0.120); movie-clustered, 186 clips, 93 movies, same caveats as above.

Scoring note (Dec 20): the job timed out before its evaluation step, so the six complete files were scored with the
project's `evaluate_generation` in a separate folder (`$SR_ROOT/score30b-20261220/`, log `out.log`), without text
metrics. The same script reproduced all seven official MTG-AD F1 values exactly. Nothing was written to the experiment
directories, so `eval/` there has no 30B Test B files. No AV_pf_T11 rerun is planned.

## After the presentation (Dec 10): follow-ups, not scheduled

### 1. Caption quality is not evaluated

Generated F1 scores placement and word budget only. The text-similarity metrics we compute barely move across
pick sets, even for the oracle (B1 Qwen2.5, MTG-AD, per-video mean): BERTScore 0.872–0.873, sentence cosine
0.436–0.446, CLIP-text 0.518–0.533 (U → O). So they cannot tell good captions from bad, and Qwen2.5 captions read
far worse than the human AD. Ideas, not scheduled: (1) blind human rating of 30–50 captions per model vs human AD;
(2) LLM-as-judge checked against (1); (3) richer generator input (previous captions, names, dialogue transcript,
resolution); (4) compare wording across B1–B4 model sizes.

### 2. Where AV and audio-only pick differently (CPU only, on existing frozen picks)

**Done Dec 20 (post-hoc, exploratory): [analysis/README.md](analysis/README.md).** AV_v2's gain comes from its visual
terms, not the headroom penalty (tuning sets: +0.028 MTG-AD, +0.016 REFRAMED). Both selectors pick the same pauses;
they differ in when inside a long pause to speak, which is also where 61-75% of jointly missed AD starts lie.
Original plan:

AV_v2 ties A_cue on REFRAMED test-v2 in B0, B1 and B2, wins on MTG-AD (+0.034) and is borderline on Test B (+0.016),
while the oracle sits far above both (0.705 vs ~0.475 generated F1, B2 test-v2). Find out why:
- Per clip: where do AV_v2 and A_cue pick different moments, and which of the two lands nearer a human AD start?
  Does AV win on some clip types (low dialogue, action) and lose on others?
- Oracle misses: for oracle moments that neither selector reaches, are they inside the speech gaps both selectors
  consider (a timing or ranking problem the visual score could fix) or outside them (a candidate-generation
  problem, where reweighting gaps cannot help)?
- Compare test-v2 with MTG-AD to see what differs where AV does help.
Inputs: B0 selections and per-clip F1 in `outputs/experiments/sweep_test_*_v2/` (selections, eval).
Do not change the A-selector design without team sign-off; this is analysis only.
