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
| 2026-12-04 | 56401 | n2c48m24 | 33cfbdc | `reframed_dev_av_v2_repro_p0`: selector-only + moments | submitted |
| 2026-12-04 | 56402 | n2c48m24 | 33cfbdc | `reframed_dev_soundtrack_residual_v1`: selector-only + moments | submitted |
| 2026-12-04 | 56403 | c12m85-a100-1 | 33cfbdc | repro P0: generate + evaluate-generation + report, `afterok:56401` | pending (dependency) |
| 2026-12-04 | 56404 | c12m85-a100-1 | 33cfbdc | soundtrack-residual: generate + evaluate-generation + report, `afterok:56402`. Its U/V/A_cue/AV_v2/O runs have the same specs as 56403's, so they double as a determinism check. | pending (dependency) |
