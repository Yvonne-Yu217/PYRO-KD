# Soundtrack-residual experiments: run log

Plan: proposal tab "Soundtrack-Residual Selection Plan (Rishabh)". Branch `rishabh/soundtrack-residual`.
Cluster: NYU HPC Cloud Bursting via the `nyu-burst-ood` agent skill (developing), account
`csci_ga_2271-2026fa`, everything under `/scratch/rj3089/pyro-sr`. Teammates' directories are read only.

## Environment notes

- 2026-12-04: the Burst CLI's terminal WebSocket failed with `CERTIFICATE_VERIFY_FAILED` on a python.org
  macOS Python (no system CA store). Fixed locally, without disabling verification, by exporting
  `SSL_CERT_FILE` to certifi's bundle before running the CLI.
- 2026-12-04: `/scratch/yy5919/pyro-kd-derived` (datasets, caches, P1 exemplars) and Yvonne's Hugging Face
  cache are mode 700; `/scratch/yy5919/pyro-resume-results` (earlier outputs) is world-readable.
- `n2c48m24` nodes offer ~24 GB; a 32G request is rejected.

## Jobs

| Date | Job | Partition | Commit | What | Outcome |
|---|---|---|---|---|---|
| 2026-12-04 | 56221 | interactive | - | CPU Jupyter command channel for the CLI (2 h) | ended early (~35 min, 87 min still requested; Jupyter API then returned HTTP 500). Batch jobs unaffected. |
| 2026-12-04 | - | n2c48m24 | 4d8dc20 | setup, first submission | rejected at submit: memory 32G not satisfiable |
| 2026-12-04 | 56228 | n2c48m24 | bf0f42a | env overlay, Qwen2.5-VL-7B @cc59489, concept bank, tests | FAILED 1:0 after Miniforge install: `conda install` targeted the inherited Jupyter env `/share/apps/pyenv/py3.9` (EnvironmentNotWritableError). Fix: clear inherited CONDA_*/PYTHON* vars in the job. |
| 2026-12-04 | 56241 | n2c48m24 | 2136203 | setup rerun with a clean environment | submitted |
| 2026-12-04 | 56242 | n2c48m24 | 2136203 | REFRAMED dev+test rebuild (`sr_prepare_reframed.sbatch`), `--dependency=afterok:56241`, submitted with plain `sbatch` through `burst exec` because `burst submit` has no dependency option | pending (dependency) |
| 2026-12-04 | 56241 | n2c48m24 | 2136203 | (outcome) | FAILED 2:0: `hpc/setup_env.sh` has an apostrophe ("the repo's") inside its single-quoted `singularity exec ... -c '...'` block (since f138229), so part of the install ran on the host and pip wrote ~180 packages to `~/.local` (python3.9 user site). Removed exactly those (all created 05:43-05:53 by this job); fixed the comment; jobs now set PYTHONNOUSERSITE=1. 56242 was cancelled by its failed dependency. |
| 2026-12-04 | 56264 | n2c48m24 | 1a715ce | setup, third attempt | COMPLETED 0:0. torch 2.15.0+cu132, transformers 5.26.0, accelerate 1.16.0, faster-whisper 1.2.1, numpy 2.5.5, Python 3.14.10. Qwen2.5-VL-7B @cc59489 in `$SR_ROOT/hf_cache`; concept bank `$SR_ROOT/sr_concept_bank.npz` (identity a3e3f264a8984a49). |
| 2026-12-04 | 56265 | n2c48m24 | 1a715ce | REFRAMED rebuild, `afterok:56264` | FAILED 1:0 after 27 min. Split membership identical to `configs/reframed_splits.json` (dev 10, test 30); all 40 clips downloaded and preprocessed. Then my script ran `check_audio_models.py` on the HF cache and before VAD (FileNotFoundError on a clip manifest). Fixed in c9b8c46. |
| 2026-12-04 | 56272 | interactive | bccaf3f | new CPU command channel for the CLI (3 h), replacing 56221 | ended early (~1.5 h; terminal API HTTP 500), like 56221 |
| 2026-12-04 | 56285 | n2c48m24 | bccaf3f | unit tests in the HPC env (`sr_tests.sbatch`) | COMPLETED: 646 tests OK (3 skipped) |

## Caveat: library versions

`setup_env.sh` installs the latest packages, so this env (torch 2.15 / transformers 5.26) is newer than the
team's November environment. Selection is deterministic code and should match; Qwen generation may not. Any
AV_v2 reproduction gap in description quality must be read with this in mind. The earlier dev pilot also used
`max_new_tokens` 128, while `reframed_dev_av_v2.toml` uses 192.
| 2026-12-04 | 56306 | n2c48m24 | c9b8c46 | REFRAMED rebuild rerun (preprocessed clips are skipped) | COMPLETED 0:0 (1 h 35 min), but partial: AST/CLAP/Whisper checks passed; VAD, speech, event, onset and visual caches computed for 40/40 clips, 0 failed. Speech cues and bridges failed for dev and test: no local snapshot of `sentence-transformers/all-mpnet-base-v2` @e8c3b32 (the script loads it with `local_files_only`). The job exits 0 because each step is guarded with `|| echo`. |
| 2026-12-04 | 56380 | interactive | d81892d | command channel (4 h), launched with the existing portal session (no new login) | running |
| 2026-12-04 | 56396 | n2c48m24 | daaadd0 | speech cues + bridges only (`SR_ONLY_CUES=1`), after downloading the pinned sentence encoder | COMPLETED (3 min). Speech-cue reports complete (all-mpnet-base-v2 @e8c3b32); bridges `reframed-dev-bridge` (10 clips) and `reframed-test-bridge` (30), each clip with `audio_cues.json`. |
| 2026-12-04 | 56398 | c12m85-a100-1 | 33cfbdc | 15-min GPU check of the env | COMPLETED: A100-SXM4-40GB, driver 610.43.02, torch 2.15.0+cu132 sees CUDA 13.2, 4096^2 matmul ok |
| 2026-12-04 | 56401 | n2c48m24 | 33cfbdc | `reframed_dev_av_v2_repro_p0`: selector-only + moments | COMPLETED (34 s) |
| 2026-12-04 | 56402 | n2c48m24 | 33cfbdc | `reframed_dev_soundtrack_residual_v1`: selector-only + moments | COMPLETED (54 s) |
| 2026-12-04 | 56403 | c12m85-a100-1 | 33cfbdc | repro P0: generate + evaluate-generation + report, `afterok:56401` | never ran: Slurm "user env retrieval failed, requeued held"; cancelled (it would have hit the same load error) |
| 2026-12-04 | 56404 | c12m85-a100-1 | 33cfbdc | soundtrack-residual: generate + evaluate-generation + report, `afterok:56402`. Its U/V/A_cue/AV_v2/O runs have the same specs as 56403's, so they double as a determinism check. | FAILED 1:0 after 3 min: transformers 5.26 tried to fetch `kernels-community/liger-kernels` from the Hub while loading Qwen, with HF_HUB_OFFLINE=1. Fixed in 4a141a4 (`USE_HUB_KERNELS=NO`, plain SDPA as configured). |

| 2026-12-04 | 56380 | interactive | - | command channel (4 h) | ended early (~1 h), HTTP 500 again |
| 2026-12-04 | 56433 | interactive | - | command channel (4 h), existing portal session | running |
| 2026-12-04 | 56434 | c12m85-a100-1 | 4a141a4 | repro P0: generate + evaluate-generation + report (resubmit of 56403) | CANCELLED by uid 0 before starting (system side, like 56403) |
| 2026-12-04 | 56443 | c12m85-a100-1 | 4a141a4 | fetch `all-mpnet-base-v2@main`; repro P0 generate/evaluate/report; re-evaluate + report soundtrack-residual | COMPLETED (13 min). `main` resolves to the same commit e8c3b32. Determinism: U/V/A_cue/AV_v2/O generations in the two experiments are identical (64/74/91/92/68 of the same moments: same prompts and outputs). |
| 2026-12-04 | 56433 | interactive | - | command channel | ended early (HTTP 500) |
| 2026-12-04 | 56502 | interactive | - | command channel (4 h), existing portal session; waited ~15 min in the interactive queue | running |
| 2026-12-04 | 56564 | n2c48m24 | 328e038 (`sr-frozen-v1`) | **test**: selector-only + moments, `PYRO_CACHE=reframed-test-bridge` | COMPLETED (2 min 44 s; ran at b4de0c0 = tag + analysis script; ~25 min in the CPU queue) |
| 2026-12-04 | 56565 | c12m85-a100-1 | sr-frozen-v1 (+ b4de0c0, analysis script only; not in the output-code hash) | **test**: generate + evaluate-generation + report, `afterok:56564` | CANCELLED by uid 0 at 11:00:01 while pending, never started |
| 2026-12-04 | 56575 | c12m85-a100-1 | b4de0c0 | **test**: generate + evaluate-generation + report (resubmit, no dependency) | COMPLETED (finished about 07:32 by the watcher's clock), all 11 runs. Redundancy metrics computed afterward on the login node from its outputs (same scripts as dev). |
| 2026-12-04 | 56435 | c12m85-a100-1 | 4a141a4 | soundtrack-residual: generate + evaluate-generation + report (resubmit of 56404) | COMPLETED (24 min), all 11 runs. `sent_cos` unavailable: `all-mpnet-base-v2` was cached only at a pinned commit, not at `main`. The roberta-large pooler warnings come from BERTScore and are expected. |
| 2026-12-05 | 58111 | interactive | - | command channel (4 h), after the user signed in to the portal again (the previous login expired) | died (HTTP 500) after about 1.5 h |
| 2026-12-05 | 58116 | c12m85-a100-1 | 09cd6f3 | `reframed_dev_av_v2_repro_p1`: selector-only + moments + generate + evaluate-generation + report, `PYRO_P1` = Yvonne's shared copy | COMPLETED 0:0 (13 min) on the 8th start: NODE_FAIL on b-19-2 after 10 min, then six system requeues 7-10 min into each run (ending at 07:50, 08:00, ..., 08:40). Each restart reran from scratch; outputs are from the final run |
| 2026-12-05 | 58123 | n2c48m24 | 802c124 | dev-only rebuild with silero-vad 6.2.3 (`sr_prepare_dev_vad623.sbatch`) into `reframed-vad623` and `reframed-dev-bridge-vad623` | COMPLETED (24 min), PREP_DONE; overlay confirmed silero-vad 6.2.3, dev membership identical. Against Yvonne's caches: VAD IoU 0.991-1.0 on the 9 clips with speech (was 0.41-0.97), ASR word similarity 0.85-1.0 |
| 2026-12-05 | 58146 | interactive | - | command channel (4 h); 58111 died with HTTP 500 | died (HTTP 500) after about 1 h |
| 2026-12-05 | 58147 | c12m85-a100-1 | b38dd2f | AV_v2 repro P0 then P1 on `reframed-dev-bridge-vad623` (`--set experiment.name=reframed_dev_av_v2_repro_{p0,p1}_vad623`), all five stages each | COMPLETED 0:0 (28 min), both experiments |
| 2026-12-05 | 58172 | interactive | - | command channel (4 h); 58146 died with HTTP 500 after about 1 h | running |
| 2026-12-05 | 58180 | interactive | - | command channel (4 h); 58172 died with HTTP 503 | running |
| 2026-12-05 | 58184 | n2c48m24 | 688734a | caption QA: rebuild EgoSchema media (500 clips, 2 fps, 768 px) + CLIP features + U/V_local frame-QA inputs from the raw videos (`qa_egoschema_prepare.sbatch`), code from main 714cbaa | FAILED 1:0 after 13 s: source hashes matched the frozen protocol, then the media step crashed because Python 3.14's default forkserver workers cannot re-import a script read from stdin. Fixed in a338b63 (fork workers). An earlier attempt with --mem=24G was rejected by sbatch (partition cap) |
| 2026-12-05 | 58186 | n2c48m24 | a338b63 | caption QA: EgoSchema rebuild, resubmit of 58184 | COMPLETED 0:0 in 1 h 18 min: media 500/500 complete (no audio, frame coverage OK), CLIP features on CPU (72 min), four input files (pilot 10 + held-out 490, U and V_local; sha256 in `qa/egoschema/reports/inputs.sha256`) |
| 2026-12-05 | 58205 | c12m85-a100-1 | a338b63 | caption QA pilot (`qa_caption_run.sbatch`, SPLIT=pilot): frame QA on rebuilt pixels, captions P0, caption QA, question-only, scores; code from main 714cbaa | COMPLETED 0:0 in 11 min 37 s; QA_DONE; all answers valid. Results under the caption-QA section |
| 2026-12-05 | 58210 | c12m85-a100-1 | 1226d01 | caption QA held-out (490 questions), SPLIT=heldout, OVER_BUDGET=truncate, --time=12:00:00; code from main 714cbaa | FAILED 1:0 after 3 h 29 min, in step 5. Frame QA (1 h 13 min), captions (2 h 14 min, 7,350 per selector; caption errors U 2, V_local 6, i.e. over budget or cut off at 128 tokens), QA inputs (490/490, 0 skipped) and processor checks were done. In U-captions answers, question faa2a5e7 got "None of the provided options match the sequence of events described in the video. The", cut off at 16 tokens. That row is settled and counts incorrect under the protocol, but run_qa_vlm.py exits 1 on any failed row, and set -e stopped the job. The script now logs that exit and continues |
| 2026-12-05 | 58276 | c12m85-a100-1 | a44bf0d | caption QA held-out, resume of 58210 (answers and scores only; earlier steps skipped as complete) | COMPLETED 0:0 in 9 min 25 s; QA_DONE. `answers V_local-captions exit 1` and `score ... exit 1` are the expected exits for rows without a valid letter (counted incorrect). Results under the caption-QA section |

## Reproduction check: selection on rebuilt caches (dev, P0, selector-only, +/-2 s)

Same code, configs and run IDs as the team; only the input caches are rebuilt (team caches are mode 700).
References: team runs on the bridged caches in `/scratch/yy5919/pyro-resume-results/experiments`
(`reframed_dev_bridged_v1` for U/V/AV rev 1.5/O, `reframed_dev_ablation3_gated_v1` for A_cue).

| selector | run id | team macro F1 | mine | picks identical (videos) |
|---|---|---|---|---|
| U | U-6907e39b | 0.340 | 0.340 | 10/10 |
| V | V-1cd0fb55 | 0.330 | 0.323 | 2/10 |
| A_cue | A_cue-b8ed44b2 | 0.514 | 0.488 | 0/10 |
| AV_v2 | AV-6d80f7f0 | not readable | 0.483 | - |
| O | O-3152817a | 0.932 | 0.932 | 10/10 |

- U and O depend only on duration and ground truth, so they match exactly. Every V and A_cue input
  fingerprint differs from the team's.
- Example: on `q78W0DyIxH79` A_cue finds 4 feasible candidates (131 dropped as infeasible) where the team
  found 11 (120 dropped), so it picks 2 times instead of 5. My caches therefore have fewer or shorter
  usable speech gaps; small time shifts (0.55 vs 0.65 s) point to VAD differences as well.
- Recorded team versions: torch 2.14.1+cu126, transformers 5.22.2. Mine: torch 2.15.0+cu132,
  transformers 5.26.0. Silero VAD, faster-whisper and ctranslate2 versions are not recorded in readable
  team files, and the source audio was re-encoded by a fresh ffmpeg download. Resolved 2026-12-05: the
  cause is the Silero VAD version (6.3 here vs 6.2.3 in the lockfile); see "Cache comparison with Yvonne's
  share" below.
- Consequence: comparisons inside my experiments use identical inputs and are fair. Absolute numbers are not
  directly comparable with the team's; A_cue is 0.026 F1 lower on my caches.

## Waiting on Yvonne (read access requested 2026-12-04; mostly resolved 2026-12-05)

- Yvonne shared `/scratch/yy5919/pyro-repro-share-20261204` (read-only to all Burst users): the P1 prompt
  `prompts/reframed-train-p1.json` (sha256 a51d9076...4faf) and her REFRAMED dev bridge cache
  `cache/reframed-pr22-bridge` (10 clips). All 2,765 entries pass its `SHA256SUMS`. Her README asks that
  the copy be used for comparison only; inference stays on my rebuilt caches.
- The raw EgoSchema folder on Burst (`/scratch/yy5919/mtg-ad-transfer/Evaluation-datasets/egoschema/`) has
  `questions.json` and `subset_answers.json`. Her processed `cache/egoschema` was not shared, so caption QA
  (PR #30) still waits (decision: wait rather than rebuild, to keep identical pixels).
- Checked 2026-12-05 for the caption-QA run: the frozen frame-QA inputs
  (`/scratch/yy5919/pyro-kd-derived/moments/egoschema-*-v1.jsonl`) and frames
  (`/scratch/yy5919/pyro-kd-derived/cache/egoschema`) are unreadable (`pyro-kd-derived` is mode 700). The
  readable frame-QA predictions (`/scratch/yy5919/pyro-resume-results/egoschema-heldout/{U,V_local}.jsonl`)
  and the information-value QA inputs (`/scratch/yy5919/pyro-information-value-20261203/*/qa-inputs`) all
  point into that private cache, so neither the pilot nor the held-out caption QA can run yet.
- Decision (user, 2026-12-05): rebuild EgoSchema from the raw videos instead of waiting. `questions.json`
  and `subset_answers.json` on Burst match the frozen protocol hashes (92c61d06..., a38d0aef...). Because
  the frames will not be byte-identical to the team's, frame QA is rerun on the rebuilt pixels and serves
  as the caption-QA frame baseline; the team's published frame-QA scores are compared only descriptively.
  Pilot first; the held-out run waits for the defaults to be frozen (protocol step 6).
- Rebuild check (job 58186, 2026-12-05): my held-out frame selections match the team's frame-QA predictions
  (`/scratch/yy5919/pyro-resume-results/egoschema-heldout/{U,V_local}.jsonl`): U `selected_times` identical on
  490/490, V_local on 489/490. The one difference (83acbfe5-4c09-440c-ab8b-62479b2915df) swaps a single frame
  (mine 53.5 s, team 89.0 s), most likely a near-tie from computing CLIP features on CPU. The selections are
  effectively the team's, so only pixel-level differences (re-encoded frames) separate the two frame baselines.

### Caption-QA pilot (job 58205, 10 questions, protocol steps 1-5 and 7)

| Condition | Correct / 10 | Valid answers |
|---|---|---|
| Frame QA, U (15 frames) | 10 | 10 |
| Frame QA, V_local | 9 | 10 |
| Captions from U frames | 10 | 10 |
| Captions from V_local frames | 9 | 10 |
| Question only | 4 | 10 |

- Pipeline check, not a result: 10 questions are too few to separate the conditions, and frame QA is at the
  ceiling. What the pilot shows is that every step runs end to end on the rebuild.
- Captions: 150 per condition (15 per question), word limit 15 (no-audio budget), mean 7.3 (U) and 7.5
  (V_local) words, 0 over budget, 0 empty, 0 dropped. About 100-120 caption words per question. Examples:
  "man picks up cinder blocks from ground.", "man walks on dirt ground with bricks and bucket."
- Both text-only processor checks pass (10/10 questions, full coverage). Caption-QA inputs bind to the
  frame-QA predictions on the same pixels (sha256 recorded in the `*-captions-qa.jsonl.report.json` files).
- Open choice before held-out (protocol step 6): over-budget captions dropped (default) or truncated. No
  pilot caption was over budget, so the pilot gives no evidence either way.
- **Freeze (user, 2026-12-05, after the pilot and before any held-out inference): over-budget captions are
  truncated** (`--over-budget truncate`); every other setting stays at the protocol default. Passed to
  `build_caption_qa_inputs.py` through `OVER_BUDGET` in `qa_caption_run.sbatch`, which refuses a held-out run
  without it. Deviation from protocol step 6: the team's plan configs on main
  (`configs/egoschema_caption_qa_plan.json`, comparisons config) were not marked frozen, because that is team
  code; the freeze is recorded here and in each `*-captions-qa.jsonl.report.json` (`over_budget`). The pilot ran
  with drop, which gives identical inputs because no pilot caption was over budget.

### Caption-QA held-out result (jobs 58210 + 58276, 490 questions, exploratory extension)

Run from main 714cbaa (clean worktree) on the rebuilt EgoSchema cache, over-budget captions truncated.
Step 8 ran with my frame-QA run on the same pixels as the U frame baseline (the team's published U is not
bound to these pixels).

| Condition | Correct / 490 | Accuracy | Video-mean 95% CI | Not a valid letter | Team's published |
|---|---|---|---|---|---|
| Frame QA, U | 319 | 0.651 | | 0 | 319, 0.651 |
| Frame QA, V_local | 310 | 0.633 | | 0 | 311, 0.635 |
| Captions from U frames | 295 | 0.602 | [0.559, 0.647] | 1 (cut off) | |
| Captions from V_local frames | 294 | 0.600 | [0.555, 0.643] | 3 (1 invalid, 2 cut off) | |
| Question only | 146 | 0.298 | [0.257, 0.339] | 0 | |

Predeclared comparisons (`configs/egoschema_caption_qa_comparisons.json`; by video, 10,000 bootstrap resamples,
seed 0, permutation Wilcoxon, Holm over 3):

| Comparison | Difference | 95% CI | p | Holm p |
|---|---|---|---|---|
| U captions minus U frames | -0.049 | [-0.094, -0.004] | 0.040 | 0.081 |
| U captions minus question only | +0.304 | [+0.251, +0.355] | 0.0002 | 0.0006 |
| V_local captions minus U captions | -0.002 | [-0.033, +0.031] | 0.997 | 0.997 |

- The 15 captions per video (about 110 words) carry most of what the frames give: question-only is at 0.30
  (chance is 0.20), captions at 0.60, frames at 0.65. Captions are 4.9 points below frames; the pointwise
  interval excludes 0 but the Holm-adjusted p does not pass 0.05, so this is not a significant loss.
- Selecting frames with V_local instead of uniformly makes no difference to caption QA (-0.2 points).
- Rebuild check: my frame QA on rebuilt pixels reproduces the team's published U exactly (319/490) and
  V_local within one question (310 vs 311), consistent with the 489/490 identical V_local selections.
- Captions: U 7,348 used + 1 truncated + 1 dropped (cut off at 128 tokens) of 7,350; V_local 7,344 + 3 + 3.
  No question was skipped. Truncation affected 4 of 14,700 captions, so drop vs truncate cannot matter here.
- Outputs: `/scratch/rj3089/pyro-sr/qa/egoschema/heldout/` (`summary.md`, `comparisons.json`, `paired.jsonl`,
  evaluation JSONs).

## Cache comparison with Yvonne's share (2026-12-05): the VAD version explains the reproduction gap

Per clip, her `reframed-pr22-bridge` vs my `reframed-dev-bridge` (script `$SR_ROOT/reports/cmp_caches.py`,
output `$SR_ROOT/reports/cache-compare-yvonne.json`):
- Audio: same length on all 10 clips, never byte-identical, waveform correlation 0.9986-0.99996.
- Frames: same count and size (768x432), never byte-identical, mean pixel difference 0.3-1.2 of 255.
- AST tagger: same model and labels; mean posterior difference 0.0001-0.0002, top-1 agreement 97.5-100%.
- VAD (same settings, threshold 0.5): speech IoU 0.41-0.97 (1.0 on the speech-free clip). The big gaps are
  whole extra segments in my rebuild, not shifted edges: KqNcAcZWNijZ 8.8 s vs 21.2 s of speech,
  QP7CsuF86J2V 15.0 vs 25.4 s, nhzM_vBuMrVq 49.6 vs 55.0 s. ASR (VAD-gated) and speech cues follow.

Isolation (`$SR_ROOT/reports/vad_swap.py`): rerunning VAD on *her* WAVs
- with my env (silero-vad 6.3, torch 2.15) reproduces *my* segments (IoU 0.98-1.0 vs mine, 0.40-0.97 vs hers);
- with silero-vad 6.2.3 (installed with --no-deps into `$SR_ROOT/tmp/silero623`, same torch 2.15) reproduces
  *her* segments exactly on 10/10 clips (`vad-swap-yvonne-silero623.json`).

So the decode differences do not matter for VAD; the Silero VAD version does. `uv.lock` pins silero-vad
6.2.3, but `hpc/setup_env.sh` runs an unpinned `pip install --upgrade ... silero-vad`, which installed 6.3.
This explains the V and A_cue selection gaps in the reproduction check above (gap-based features and word
limits come from VAD).

What this means:
- Comparisons inside my experiments, including the frozen test, use identical inputs for every selector and
  stay valid. Absolute numbers are on 6.3-VAD caches and are not directly comparable with the team's.
- The frozen test is not rerun. Dev was rebuilt with silero-vad 6.2.3 (job 58123) for the AV_v2
  reproduction: VAD now matches hers (IoU 0.991-1.0; the few-tenths-of-a-second residue comes from the WAV
  decode). Whisper output still differs slightly (word similarity 0.85-1.0), so the reproduction is close
  rather than byte-exact.
- Team fix to propose: pin silero-vad (and the other audio packages) in `hpc/setup_env.sh` to the lockfile.

## AV_v2 reproduction, P0 and P1, on VAD-matched caches (2026-12-05, jobs 58116 and 58147)

Four experiments, same code and configs. "6.3" = my original rebuild (`reframed-dev-bridge`); "6.2.3" = the
dev rebuild with the lockfile's Silero VAD (`reframed-dev-bridge-vad623`, job 58123). P1 exemplars come from
Yvonne's shared copy. Team selection references as in the reproduction check above.

Selector-only macro F1 (+/-2 s; identical for P0 and P1, since selection does not use the prior):

| selector | team | 6.3 | 6.2.3 | picks identical to team (videos), 6.3 -> 6.2.3 |
|---|---|---|---|---|
| U | 0.340 | 0.340 | 0.340 | 10/10 -> 10/10 |
| V | 0.330 | 0.323 | 0.323 | 2/10 -> 2/10 |
| A_cue | 0.514 | 0.488 | 0.505 | 0/10 -> 5/10 (95 picks, as the team; was 91) |
| AV_v2 | not readable | 0.483 | 0.518 | - |
| O | 0.932 | 0.932 | 0.932 | 10/10 |

Generated macro F1 (Qwen2.5-VL-7B, P0 / P1). Team reference: the latest-main baseline (main 3840197, jobs
55320/55393) in `docs/information-value-results/baseline-results.md` on `research/ad-information-value-20261203`,
whose AV rows are AV_v2:

| selector | team baseline | 6.3 | 6.2.3 |
|---|---|---|---|
| U | 0.223 / 0.219 | 0.186 / 0.199 | 0.216 / 0.219 |
| V | 0.291 / 0.292 | 0.270 / 0.260 | 0.276 / 0.287 |
| A_cue | 0.481 / 0.510 | 0.439 / 0.414 | 0.487 / 0.413 |
| AV_v2 | 0.480 / 0.500 | 0.455 / 0.425 | 0.520 / 0.434 |
| O | 0.626 / 0.631 | 0.590 / 0.548 | 0.622 / 0.631 |

Reading:
- Matching the VAD version closes most of the gap. A_cue selection goes from 0.488 to 0.505 (team 0.514) and
  half the clips now get exactly the team's picks; generated F1 for U and O is within 0.007 of the team's,
  where it was 0.03-0.04 below.
- The rest is not VAD: V does not use VAD and still matches on only 2/10 clips (frames are re-encoded and
  never byte-identical; CLIP features follow), and Whisper output differs slightly (word similarity
  0.85-1.0), which moves speech cues and A_cue/AV_v2 on the other 5 clips.
- AV_v2 on VAD-matched caches: 0.518 selector F1 and 0.520 generated F1 (P0), above A_cue (0.505 / 0.487)
  on the same inputs. On 6.3 caches it was 0.483 / 0.455. The AV_v2 numbers in my soundtrack-residual dev
  and test results are on 6.3 caches, like every other selector there.
- P0 reproduces: on VAD-matched caches every P0 generated F1 is within 0.04 of the team's (U, A_cue, O
  within 0.007; AV_v2 0.520 vs 0.480).
- P1 vs the team: the team's P1 raises A_cue (0.481 -> 0.510) and AV_v2 (0.480 -> 0.500); mine lowers them
  (0.487 -> 0.413, 0.520 -> 0.434). Investigated below; it is one fragile clip, not a P1 effect.
- Recommendation for the team: pin silero-vad (and the audio stack) in `hpc/setup_env.sh` to `uv.lock`.

### Why my P1 drops A_cue and AV_v2 (investigated 2026-12-05)

Per-clip generated F1 recomputed from both sides' generation files with the repo's `ground_truth` and
`temporal_precision_recall_f1` (`$SR_ROOT/reports/p1_pervideo.py`; it reproduces all eight reported macro
values). The team's generations are in `/scratch/yy5919/pyro-information-value-20261203/baseline-results/
experiments/reframed_dev_av_v2/generations` (readable; its eval files are not).

- One clip carries the drop. `CxWby8RuUwU6` has 2 moments with word limits 7 and 4. Under my P1 both
  descriptions overrun by 1-2 words ("Two women hug, one leans head on shoulder." = 8 words; "woman hugs
  another woman near car." = 6) and are rejected under `word_limit_policy = "flag"`, so the clip's F1 goes
  0.8 -> 0.0, which alone is -0.08 macro F1. The team's P1 outputs fit exactly (7 and 4 words). Both
  selectors pick the same two moments there, so both drop.
- Without that clip, P1 - P0 is about zero on my side (A_cue 0.453 -> 0.459, AV_v2 0.489 -> 0.482) and
  +0.02 to +0.03 on the team's (0.446 -> 0.478, 0.444 -> 0.467), mostly from `v2gCnXXTSp6W` (6 moments,
  3 valid for the team vs 2 for me under P1).
- Inputs: the two prompts for that clip differ by a single ASR word in the audio timeline ("butt." vs
  "spot.", Whisper). Across all 95 A_cue P1 moments, 51 prompts are byte-identical to the team's, and only
  8 of those 51 outputs are identical. So most of the divergence is generation itself (torch 2.15 /
  transformers 5.26 here vs 2.14.1 / 5.22.2), not inputs; the same was seen for P0 (5 of 19).
- Conclusion: the P1 gap is not evidence that P1 hurts audio selectors. It shows that generated F1 on 10
  clips is fragile: a clip with few, tightly limited moments flips between 0.8 and 0 on a one-word
  difference in output length. Selector-only F1 (the primary metric in my plan) does not have this cliff.
  An exact P1 reproduction would need the team's torch/transformers versions; not attempted.

## Dev results, P0 (job 56435; one experiment, identical inputs for every selector)

Generation-matrix macro F1 (placement with real word counts, +/-2 s) and text metrics; selector-only F1 for reference.
Dialogue redundancy = share of an AD's content words found in the ASR within +/-10 s (`eval/dialogue_redundancy.json`).

| selector | selector-only F1 | generated F1 [95% CI] | over budget | BERTScore | CLIP text | redundancy mean / any-overlap / video macro |
|---|---|---|---|---|---|---|
| U | 0.340 | 0.186 [0.071, 0.314] | 0.387 | 0.858 | 0.451 | 0.012 / 0.038 / 0.009 |
| V | 0.323 | 0.270 [0.166, 0.369] | 0.202 | 0.865 | 0.473 | 0.004 / 0.032 / 0.003 |
| A_cue | 0.488 | 0.439 [0.360, 0.518] | 0.058 | 0.865 | 0.456 | 0.009 / 0.058 / 0.018 |
| AV_v2 | 0.483 | 0.455 [0.367, 0.539] | 0.075 | 0.865 | 0.452 | 0.009 / 0.045 / 0.015 |
| O | 0.932 | 0.590 [0.382, 0.764] | 0.217 | 0.867 | 0.461 | 0.005 / 0.032 / 0.004 |
| V_sr_flat | 0.434 | 0.395 [0.318, 0.477] | 0.084 | 0.867 | 0.460 | 0.009 / 0.047 / 0.018 |
| V_sr_hier | 0.423 | 0.362 [0.282, 0.450] | 0.091 | 0.868 | 0.454 | 0.008 / 0.036 / 0.016 |
| A_sr_flat | 0.400 | 0.345 [0.235, 0.459] | 0.086 | 0.869 | 0.456 | 0.014 / 0.049 / 0.034 |
| A_sr_hier | 0.368 | 0.316 [0.206, 0.429] | 0.078 | 0.866 | 0.450 | 0.010 / 0.035 / 0.031 |
| AV_sr_flat | 0.381 | 0.343 [0.269, 0.431] | 0.074 | 0.865 | 0.457 | 0.008 / 0.035 / 0.016 |
| AV_sr_hier | 0.411 | 0.349 [0.267, 0.445] | 0.091 | 0.866 | 0.469 | 0.011 / 0.048 / 0.018 |

Predeclared contrasts on dialogue redundancy (video means, n=10, bootstrap 95% CI, seed 0):
AV_sr_flat - V_sr_flat -0.002 [-0.005, 0.000]; AV_sr_hier - AV_sr_flat +0.002 [0.000, +0.006];
AV_sr_flat - AV_v2 +0.001 [-0.004, +0.008].

Reading (dev, 10 clips, exploratory):
- Timing: no soundtrack-residual variant beats A_cue or AV_v2 (AV_sr_flat - AV_v2 = -0.11 generated F1).
  V_sr beats plain V by +0.11 to +0.13, so the concept-bank importance helps on its own; subtracting audio
  coverage (AV_sr) lowers it again. Hierarchical vs flat is mixed (+0.006 AV, -0.03 V, -0.03 A).
- Redundancy is at the floor for every selector: about 1% of content words, 3-6% of descriptions with any
  overlap. Qwen P0 descriptions of frames rarely restate dialogue, so this metric cannot show the benefit the
  method targets, and the three predeclared contrasts are all within +/-0.002. Sound-event redundancy (AD
  naming a sound the tagger hears) is not measured; adding it now would be post hoc and exploratory.
- BERTScore (0.858-0.869) and CLIP text (0.450-0.473) barely separate selectors.

## Description quality vs the team's earlier runs

U has identical timestamps here and in the team's pilot (`reframed_local_dev_pilot_v1`), so it isolates the
generation side. Of 62 shared U moments, only 19 prompts are identical: each moment's word limit comes from
the speech gaps, which differ on rebuilt caches. Of those 19, only 5 outputs are identical (pilot used
`max_new_tokens` 128 vs 192 here, and torch/transformers versions differ). Generated F1 is lower across
the board (U 0.186 vs 0.223, V 0.270 vs 0.291, A_cue 0.439 vs 0.477-0.481, AV_v2 0.455 vs 0.480,
O 0.590 vs 0.626), so the gap comes from both inputs (word limits) and generation (versions), not from the
selectors.

Sentence cosine (all-mpnet-base-v2, after job 56443): U 0.314, V 0.306, A_cue 0.265, AV_v2 0.264, O 0.289,
V_sr flat/hier 0.274/0.264, A_sr 0.255/0.245, AV_sr 0.291/0.293. U and V score highest with the lowest
placement F1, so this metric does not track placement quality here; it is not used for any decision.

## Exploratory metric: sound redundancy (defined 2026-12-04, before computing it)

Added after the dev results above because dialogue redundancy sat at its floor; report as exploratory.
Code: `src/evaluation/sound_redundancy.py`, `scripts/evaluate_sound_redundancy.py`, tests in
`tests/test_sound_redundancy.py`.

- A description *mentions* a sound concept when it contains one of that concept's words (fixed lexicon for
  the 16 sound-paired concepts in `configs/soundtrack_residual.json`, same stemming as dialogue redundancy).
- A mention is *heard* when any AudioSet label paired with the concept reaches posterior >= 0.2 within
  +/-1.5 s of the moment (the method's own `audio.posterior_saturation` and `audio.window_seconds`).
- Primary outcome: *sound-redundant rate*, the share of successful descriptions with >= 1 heard mention,
  averaged per video. Secondary: mention rate, heard share of mentions.
- Contrasts: the same three as before (AV_sr_flat - V_sr_flat, AV_sr_hier - AV_sr_flat,
  AV_sr_flat - AV_v2), video-level paired bootstrap, 10,000 resamples, seed 0. Lower is better.
- Caveat: it uses the tagger and concept-sound pairs AV_sr is built on, so it tests whether the generated
  text follows the selector's intent, not redundancy as a listener perceives it.

### Sound-redundancy results (dev, P0, `eval/sound_redundancy.json`, computed after the definition commit 9bf4924)

| selector | descriptions | redundant (pooled / video macro) | mention rate (video macro) | heard share of mentions | generated F1 |
|---|---|---|---|---|---|
| U | 53 | 0.151 / 0.183 | 0.588 | 0.192 | 0.186 |
| V | 62 | 0.177 / 0.160 | 0.481 | 0.197 | 0.270 |
| A_cue | 86 | 0.140 / 0.106 | 0.416 | 0.189 | 0.439 |
| AV_v2 | 89 | 0.146 / 0.113 | 0.415 | 0.195 | 0.455 |
| O | 63 | 0.111 / 0.089 | 0.486 | 0.160 | 0.590 |
| V_sr_flat | 85 | 0.200 / 0.143 | 0.468 | 0.238 | 0.395 |
| V_sr_hier | 83 | 0.169 / 0.119 | 0.446 | 0.203 | 0.362 |
| A_sr_flat | 82 | 0.085 / 0.050 | 0.378 | 0.129 | 0.345 |
| A_sr_hier | 86 | 0.116 / 0.077 | 0.383 | 0.182 | 0.316 |
| AV_sr_flat | 85 | 0.118 / 0.088 | 0.425 | 0.145 | 0.343 |
| AV_sr_hier | 83 | 0.108 / 0.082 | 0.382 | 0.136 | 0.349 |

Contrasts on the sound-redundant rate (video level, n=10, bootstrap 95% CI, seed 0; lower is better):
- AV_sr_flat - V_sr_flat: -0.055 [-0.110, 0.000]
- AV_sr_hier - AV_sr_flat: -0.006 [-0.021, +0.003]
- AV_sr_flat - AV_v2: -0.025 [-0.054, 0.000]

Reading (exploratory; 10 clips; the metric shares AV_sr's tagger and pairs):
- Unlike dialogue redundancy, this metric is off the floor: half the descriptions name a sound-paired concept,
  and 5-18% (video macro) name one the tagger hears nearby.
- The residual term does what it is built to do: AV_sr_flat produces fewer sound-redundant descriptions
  than V_sr_flat (0.088 vs 0.143, about 40% fewer) and somewhat fewer than AV_v2 (0.088 vs 0.113). Both
  intervals reach zero, so on dev this is a direction, not an effect.
- It costs placement: AV_sr_flat is 0.05 generated F1 below V_sr_flat and 0.11 below AV_v2.
- Hierarchical vs flat: no difference here.
- At the oracle times (where human describers placed AD), Qwen's descriptions are also low (0.089): the times
  humans chose tend to be ones where naming an audible sound is less likely. This is about the times, not
  the human text; scoring the human AD itself would test the premise directly (not done).

## Freeze (2026-12-04, before the single test run)

No selector constant was revised on dev (0 of the 2 allowed revisions used). Frozen at the commit tagged
`sr-frozen-v1` (the commit that adds this section).

- Method config `configs/soundtrack_residual.json`: sha256 a03e77e6…33c8, config_identity ae73029d7c3170a3
- Concept bank `$SR_ROOT/sr_concept_bank.npz`: sha256 ad7be867…c1, bank_identity a3e3f264a8984a49
- Splits `configs/reframed_splits.json`: sha256 96bc45ba…c22c6 (30 test clips, 10 movies x 3)
- Test config `configs/experiments/reframed_test_soundtrack_residual.toml`: sha256 971795ae…bf0; differs from
  the dev config only in experiment name, allow_test, split and subset
- Test inputs: `$SR_ROOT/reports/test-bridge-inputs.sha256` (31 files in `reframed-test-bridge`, list sha256
  8fec2b0b…c7) and `$SR_ROOT/reports/test-visual-inputs.sha256` (90 files, list sha256 dd230cfd…f28)
- Model: Qwen2.5-VL-7B-Instruct @cc59489, P0, temperature 0, max_new_tokens 192, `USE_HUB_KERNELS=NO`

Test analysis, as in the plan (section 5-6):
- Primary: selector-only temporal F1 at +/-2 s vs human AD starts, per clip.
- Contrasts: (1) AV_sr_flat - V_sr_flat, (2) AV_sr_hier - AV_sr_flat, (3) AV_sr_flat - AV_v2.
  Movie-clustered paired bootstrap 95% CI (10,000 resamples, seed 0), Wilcoxon signed-rank on clip
  differences, Holm across the three.
- Descriptive only: generated-description metrics, dialogue redundancy, and the sound-mention diagnostic
  (planned in section 6 as "partly circular"; the dev metric above implements it).
- Still to do from the plan, not affecting the frozen method: failure review of >= 20 dev picks per
  condition with frames; Piper TTS speech collision.

## Cluster note: pending GPU jobs cancelled on the hour

56434 (09:00:01) and 56565 (11:00:01) were cancelled by uid 0 while still pending with no node assigned;
56403 sat "user env retrieval failed, requeued held" and was cancelled at 08:54. GPU jobs that started
within a few minutes (56398, 56435, 56443) ran normally. Pending `c12m85-a100-1` jobs seem to be swept at
the top of the hour; resubmit if one has not started by then. Not confirmed with HPC staff.

## TEST RESULT (frozen, single run, 2026-12-04): predeclared contrasts on selector-only F1

REFRAMED frozen test, 30 clips from 10 movies (3 each); `eval/selection_metrics.json` and
`eval/sr_contrasts.json` in `$SR_ROOT/outputs/experiments/reframed_test_soundtrack_residual_v1`.

| selector | macro F1 [95% CI] | P | R | silent-GT recall |
|---|---|---|---|---|
| U | 0.311 [0.243, 0.378] | 0.404 | 0.269 | 0.583 |
| V | 0.367 [0.312, 0.419] | 0.439 | 0.362 | 0.167 |
| A_cue | 0.485 [0.422, 0.545] | 0.557 | 0.506 | 0.000 |
| AV_v2 | 0.517 [0.452, 0.577] | 0.597 | 0.531 | 0.000 |
| O (oracle) | 0.839 [0.784, 0.891] | 1.000 | 0.750 | 0.750 |
| V_sr_flat | 0.465 [0.403, 0.522] | 0.541 | 0.481 | 0.750 |
| V_sr_hier | 0.448 [0.381, 0.510] | 0.520 | 0.466 | 0.667 |
| A_sr_flat | 0.416 [0.361, 0.468] | 0.483 | 0.432 | 0.417 |
| A_sr_hier | 0.424 [0.369, 0.475] | 0.486 | 0.441 | 0.500 |
| AV_sr_flat | 0.465 [0.406, 0.520] | 0.542 | 0.480 | 0.583 |
| AV_sr_hier | 0.444 [0.384, 0.500] | 0.518 | 0.459 | 0.417 |

Predeclared contrasts (movie-clustered paired bootstrap, 10,000 resamples, seed 0; Wilcoxon on clip
differences; Holm across the three):

| contrast | mean diff [95% CI] | Wilcoxon p | Holm p |
|---|---|---|---|
| (1) AV_sr_flat - V_sr_flat | -0.000 [-0.014, +0.013] | 0.813 | 0.813 |
| (2) AV_sr_hier - AV_sr_flat | -0.021 [-0.056, +0.012] | 0.191 | 0.382 |
| (3) AV_sr_flat - AV_v2 | -0.052 [-0.103, -0.000] | 0.099 | 0.297 |

Reading:
- (1) The soundtrack discount does not change timing quality on test (difference 0.000, CI within +/-0.014).
  On dev it cost 0.05; that did not replicate.
- (2) Hierarchical allocation does not help; the point estimate is negative.
- (3) AV_sr_flat is 0.052 F1 below the team's AV_v2. The clustered CI just reaches zero and the Holm-adjusted
  test is not significant, so this is a likely deficit, not a demonstrated one. No contrast is significant.
- Descriptive: the concept-bank score replicates its dev gain over change-based V (V_sr_flat 0.465 vs V
  0.367). Silent-GT recall (0.58-0.75 for the sr selectors vs 0.00 for A_cue and AV_v2) rests on only 8 of
  548 human AD starts in 6 clips, so it is anecdotal. AV_v2 remains the best non-oracle selector.

### Test, descriptive only: generated descriptions and redundancy

Not part of the predeclared test; reported as planned (section 6). Generated F1 counts only descriptions
that pass the word budget; `errors` in `tables/generation_matrix.md` are over-budget rows, not crashes.

| selector | generated F1 [95% CI] | BERTScore | CLIP text | dialogue overlap (mean / any) | sound-redundant (pooled / video macro) | mention rate (macro) | heard share |
|---|---|---|---|---|---|---|---|
| U | 0.265 [0.202, 0.327] | 0.866 | 0.410 | 0.007 / 0.029 | 0.066 / 0.054 | 0.365 | 0.098 |
| V | 0.318 [0.253, 0.382] | 0.867 | 0.406 | 0.008 / 0.044 | 0.056 / 0.073 | 0.454 | 0.079 |
| A_cue | 0.499 [0.427, 0.570] | 0.868 | 0.422 | 0.006 / 0.040 | 0.085 / 0.073 | 0.376 | 0.131 |
| AV_v2 | 0.542 [0.465, 0.617] | 0.868 | 0.417 | 0.007 / 0.040 | 0.086 / 0.075 | 0.417 | 0.122 |
| O (oracle) | 0.692 [0.591, 0.780] | 0.871 | 0.422 | 0.006 / 0.029 | 0.065 / 0.066 | 0.390 | 0.099 |
| V_sr_flat | 0.453 [0.385, 0.517] | 0.870 | 0.453 | 0.007 / 0.036 | 0.085 / 0.065 | 0.398 | 0.121 |
| V_sr_hier | 0.433 [0.360, 0.500] | 0.872 | 0.453 | 0.008 / 0.042 | 0.087 / 0.077 | 0.376 | 0.140 |
| A_sr_flat | 0.374 [0.313, 0.432] | 0.869 | 0.435 | 0.010 / 0.045 | 0.003 / 0.006 | 0.289 | 0.006 |
| A_sr_hier | 0.381 [0.326, 0.432] | 0.870 | 0.448 | 0.010 / 0.045 | 0.008 / 0.011 | 0.315 | 0.016 |
| AV_sr_flat | 0.447 [0.381, 0.509] | 0.869 | 0.445 | 0.007 / 0.039 | 0.053 / 0.047 | 0.363 | 0.086 |
| AV_sr_hier | 0.426 [0.360, 0.490] | 0.871 | 0.450 | 0.008 / 0.045 | 0.068 / 0.063 | 0.364 | 0.119 |

Sound-redundant rate, same three contrasts (video level, movie-clustered bootstrap, 10,000 resamples,
seed 0, no test; 29 clips, because one clip has no scorable description in one of the runs; lower is better):
- AV_sr_flat - V_sr_flat: -0.018 [-0.045, +0.000]
- AV_sr_hier - AV_sr_flat: +0.017 [+0.003, +0.031]
- AV_sr_flat - AV_v2: -0.031 [-0.049, -0.013]

Reading (descriptive; the metric shares AV_sr's tagger and concept-sound pairs, so it is partly circular):
- The direction seen on dev holds on test: AV_sr_flat names a sound the tagger hears less often than V_sr_flat
  (about 0.05 vs 0.07 macro) and than AV_v2 (0.047 vs 0.075). On test this comes with no timing cost
  against V_sr_flat (contrast 1 above), but still 0.052 selector F1 below AV_v2.
- A_sr (audio-residual only) nearly eliminates heard mentions (0.006) but places worse (0.416 selector F1).
- Hierarchical allocation is slightly more sound-redundant than flat here.
- Dialogue overlap stays at its floor (under 1% of words) for every selector, as on dev.
- BERTScore and CLIP text barely separate selectors; the sr selectors have slightly higher CLIP text
  (0.435-0.453 vs 0.406-0.422), which may reflect the concept bank favoring visually nameable moments.

Files: `eval/dialogue_redundancy.json`, `eval/sound_redundancy.json` in the test experiment directory;
summary script `$SR_ROOT/reports/sr_test_redundancy.py`.

## AV vs audio-only analysis (2026-12-08, descriptive, after the freeze)

Script `docs/results/soundtrack-residual/analysis/av_vs_audio_diagnostics.py` (0d887cb), run on the Burst
CPU session; output `$SR_ROOT/reports/av_vs_audio.json`. Write-up: Claude Doc "Test-run analysis: can AV beat
audio-only selection?" (https://claude.ai/artifact/X4Rw5DeYVhcXA4VtkzXFXB).

- Part A (test, read-only) reproduces every frozen selector F1. Picks in pauses fitting 12+ words hit 51-61%
  for all selectors; A_cue and AV_v2 put 84% of picks there, AV_sr_flat 71%. Re-weighting AV_sr_flat's per-length
  hit rates to AV_v2's mix closes about 60% of its precision gap. AV_v2 picks are within 2 s of an A_cue pick 77%
  of the time. Human AD starts: median 6.3 s after speech ends, 36% within 2 s, 7.5% inside speech.
- Post-hoc test comparisons with A_cue (movie-clustered bootstrap, seed 0): AV_v2 +0.032 [+0.003, +0.063]
  (Wilcoxon p 0.081); AV_sr_flat -0.020 [-0.074, +0.036]; V_sr_flat -0.020 [-0.071, +0.032].
- Part B (dev only, 10 clips; weight 0 reproduces A_cue 0.488, AV_v2 0.483, AV_sr_flat 0.381):
  AV_sr_flat + w*GF: 0.381 / 0.380 / 0.405 / 0.395 (w = 0 / 0.25 / 0.5 / 1);
  A_cue + lam*SRinfo: 0.488 / 0.498 / 0.489 / 0.473; AV_v2 + lam*SRinfo: 0.483 / 0.452 / 0.467 / 0.449.
