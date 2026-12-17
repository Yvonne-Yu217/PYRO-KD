# Architecture

PYRO-KD chooses the moments where a frozen multimodal language model (MLLM) writes
inline audio description (AD), and checks the same selectors on long-video
question answering (QA). The pipeline is a chain of resumable stages. Each stage
reads the previous stage's validated cache and skips work that is already
current. For the research context see [README.md](README.md); for current status
see [docs/EXPERIMENT_STATUS.md](docs/EXPERIMENT_STATUS.md).

## Layout

| Path | Contents |
| --- | --- |
| `src/datasets/` | Dataset adapters and validators (MTG-AD, REFRAMED, EgoSchema), subtitle parsing, frozen subset membership, pre-commitment checks. |
| `src/utils/` | Media extraction (ffmpeg), Silero VAD gap detection, feature caching and cache validation, the original audio (`A`) and visual (`V`) selectors. |
| `src/audio/` | Audio cue stack: VAD-gated Whisper ASR, AudioSet/CLAP sound tagging, non-speech event salience, speech cues, compact audio timelines. |
| `src/selection/` | One interface over all selectors: the registry (`U`, `O`, `A`, `V`, and the two-stage presets `AV`, `A_cue`, `V_mem`), cue bundles, hierarchical budgets. |
| `src/generation/` | Prompt builders (P0, P1, label-free QA), model backends, resumable JSONL output and recovery, provenance and budget repair. |
| `src/evaluation/` | Temporal precision/recall/F1, text metrics, speech-overlap and placement diagnostics, QA scoring, bootstrap and signed-rank statistics. |
| `src/experiments/` | TOML config loading, the 5 x 2 x 2 matrix and ablations, stage runners (select, generate, evaluate, report), dev-only weight tuning. |
| `scripts/` | Command-line entry points: dataset preparation, cache builders, experiment runner, analyses, exports, plots, verification. |
| `configs/` | JSON freezes and contrasts for the recorded experiments; `configs/experiments/*.toml` experiment definitions. |
| `hpc/` | Cluster setup, Slurm stage submission, and `hpc/revision15/` (recorded drivers of the frozen runs; do not edit). |
| `tests/` | `unittest`-style tests, runnable with pytest or unittest. |
| `docs/` | Protocols, status, results (`docs/results/`), the report (`docs/report/`), slides, and the agent log. |

Each package under `src/` has its own `README.md` with a per-file table.

## Data flow

1. **Prepare** (`scripts/prepare_*.py`): frames at 2 fps and 16 kHz audio per video.
2. **Cache** (`scripts/cache_*.py`): VAD gaps, audio cues, shot cuts and visual embeddings.
3. **Select** (`scripts/run_experiment.py --stage select`): every selector returns K times in seconds; no model runs.
4. **Generate** (`--stage generate`, `scripts/run_ad_vlm.py`, `scripts/run_qa_vlm.py`): a frozen MLLM writes descriptions or answers.
5. **Evaluate and report** (`--stage evaluate-generation`, `report`, `scripts/analyze_*.py`, `scripts/export_*.py`): metrics, paired tests, tables and plots.

## Rules that shape the code

- Selectors never call a model, so selector-only runs need no GPU.
- Outputs are tied to their source commit, configuration and inputs; reusing an output after any of these changes is rejected.
- Tuning uses development data only; test data is evaluated once from frozen settings.
- Paid API calls are off by default and need an explicit spending cap.
- Shared raw datasets are read-only; data, weights and caches are never committed.

## Build and test

`uv sync` fails on macOS because `uv.lock` pins CUDA torch wheels. On the cluster use
`hpc/setup_env.sh`. For local tests, create a venv with Python 3.12 and install
`torch numpy scipy librosa soundfile silero-vad pillow pytest`, then run:

```bash
python -m pytest -q
```

Tests that need ffmpeg, a GPU or an installed Silero model are skipped or error
without them. Shell scripts are syntax-checked by `tests/test_shell_syntax.py`.
Lint the unused code with `ruff check --select F401,F841 src scripts tests`.

## Experiment commands

```bash
python scripts/run_experiment.py --config configs/experiments/mtg_ad_dev.toml --stage plan
python scripts/run_experiment.py --config configs/experiments/mtg_ad_dev.toml --stage selector-only
```

Cluster jobs are submitted with `hpc/submit_stage.sh`; reproduction commands for
the recorded results are in [docs/RESULTS_REPRODUCTION.md](docs/RESULTS_REPRODUCTION.md).
