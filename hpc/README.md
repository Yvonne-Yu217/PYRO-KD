# Running PYRO-KD on NYU HPC Cloud Bursting

These scripts are adapted from the team's VLM smoke-test bundle. They generate audio descriptions for selected video moments with frozen open VLMs.

Per the course rules, coursework runs on **HPC Cloud Bursting**, not Torch. The account is `csci_ga_2271-2026fa`, with 300 GPU-hours per student.

| File | What it does |
|---|---|
| `hpc/config.sh` | Account, partitions, paths, and the `in_env` container helper |
| `hpc/setup_env.sh` | One-time setup: Singularity overlay, Miniforge, PyTorch/transformers, and the project's own dependencies |
| `hpc/download_models.sh` | Pre-downloads Qwen3-VL-8B and Muse Glimmer 30B to `$HF_HOME` |
| `hpc/prepare_data.sh` | Downloads annotations and videos, builds the frame/audio cache and Silero VAD gap features, and writes the U and A selector moments |
| `scripts/run_ad_vlm.py` | Model-agnostic AD generation; resumes after requeue |

## Models and GPUs

| `--model` | Partition | GPU-hours / hour |
|---|---|---|
| `qwen3-vl-8b` (default) | `c12m85-a100-1` (1× A100 40 GB) | 1 |
| `muse-glimmer-30b`, bf16 (dropped from the project) | `c24m170-a100-2` (2× A100 40 GB), `--gres=gpu:2` | 2 |

The Revision 1.5 runs used Qwen2.5-VL-7B; their commands are in [docs/CAPTION_QA_PROTOCOL.md](../docs/CAPTION_QA_PROTOCOL.md).

To swap models, pass `--model qwen2.5-vl-7b` or any Hugging Face repo id. Each run's `.meta.json` records the quantization, GPU, peak memory and seconds per item. Report the quantization next to any Muse numbers.

## First-time setup (each teammate, or once in a shared folder)

Open a terminal from the OOD portal (https://ood.burst.hpc.nyu.edu/; NYU VPN required off campus), then:

```bash
cd /scratch/$USER && git clone https://github.com/Yvonne-Yu217/PYRO-KD.git && cd PYRO-KD

# CPU node for setup, downloads and data prep, so no GPU-hours are spent
srun --account=csci_ga_2271-2026fa --partition=n2c48m24 --time=02:00:00 --pty /bin/bash
bash hpc/setup_env.sh          # overlay + conda + packages (~20 min)
bash hpc/download_models.sh    # Qwen3-VL-8B + Muse Glimmer (~80 GB)
bash hpc/prepare_data.sh       # MTG-AD dev videos -> data/cache/mtg-ad, data/moments/mtg-ad_U_dev.jsonl
bash hpc/prepare_data.sh reframed   # optional: REFRAMED pilot clips
exit
```

Preparation writes `data/mtg-ad/preprocess_report.json`. If YouTube blocks the
cluster IP, copy the selected MP4s to `data/mtg-ad/videos/<video_id>.mp4` and run
`SKIP_DOWNLOAD=1 bash hpc/prepare_data.sh`. Complete unchanged caches are reused;
changed sources or missing frame/audio artifacts are rebuilt.

`prepare_data.sh` prints each video's duration drift against the annotations. It also lists any YouTube videos that are no longer available. Report those, because the test sample may need a fixed replacement rule.

## Running

```bash
bash hpc/submit_stage.sh tests           # CPU unit tests on a compute node

# Smoke test of direct generation: 4 moments on one A100
sbatch --account=csci_ga_2271-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --time=00:30:00 \
  hpc/slurm/stage.sbatch python scripts/run_ad_vlm.py --model qwen3-vl-8b --limit 4

squeue --me
tail -f logs/pyro-stage-<jobid>_*.out
```

Outputs go to `outputs/<model>/<moments>_<prior>.jsonl`, plus a `.meta.json` file. `logs/gpu-<jobid>-0.csv` (`-<task>` for array jobs) logs GPU utilisation every 30 s, for the cost section.

To check prompts and frames without a GPU:

```bash
srun --account=csci_ga_2271-2026fa --partition=interactive --time=00:30:00 --pty /bin/bash
source hpc/config.sh && in_env ro "python scripts/run_ad_vlm.py --dry-run"
```

## Moment input format

`scripts/build_moments.py` writes one JSON object per selected moment:

```json
{"id": "CUF3onU96-M_U_000", "video_id": "CUF3onU96-M", "selector": "U", "time": 16.25,
 "frames": ["data/cache/mtg-ad/CUF3onU96-M/frames/000032.jpg", "..."], "frame_times": [15.0, 16.0, 16.5, 17.0],
 "transcript": "nearby ASR text", "word_limit": null}
```

Every selector writes the same fields. That keeps the frame window, transcript context and word limit identical across U, V, A, AV and O. A `null` word limit falls back to 15 words until the VAD gap cache exists.

## Cloud Bursting rules that affect these scripts

- **20-minute idle shutdown.** Instances with low GPU use for 20 minutes are shut down. Do setup, downloads and data prep on `n2c48m24`, and use real batch sizes. If a job dies early, check `logs/gpu-<jobid>-<task>.csv` first.
- **Budget.** Each student has 300 GPU-hours. Smoke-test with `--limit`. A two-GPU job uses hours twice as fast.
- **Requeue.** Jobs use `#SBATCH --requeue`, and `run_ad_vlm.py` skips finished ids, so a requeued job resumes. A moment that hit `max_new_tokens` at temperature 0 is **not** retried with the same settings, because it would be cut off at the same place; raise `--max-new-tokens` (or sample with `--temperature`) to retry it. Other errors, such as out-of-memory, are retried. The output file is append-only, so a moment can appear more than once: `evaluate_ad.py` and the `.meta.json` counts use each moment's final state (a success supersedes earlier errors, repeated errors count once), and the evaluator reports the superseded error rows as history. The `.meta.json` is cumulative across attempts: it keeps each attempt under `attempts`, sums load and generation time, and reports the heaviest peak GPU memory.
- **Offline jobs.** Jobs set `HF_HUB_OFFLINE=1`, so run `download_models.sh` first. YouTube downloads happen only in `prepare_data.sh`.

## Smoke-test findings (synthetic 4-moment clip, 2026-11-09)

Historical: these were run with the `hpc/submit.sh` launcher and its presets, which have since been removed.

Run with `scripts/make_smoke_moments.py` (a test-pattern clip, so this checks the pipeline and cost, not description quality).

| Model and setup | Result |
|---|---|
| Qwen3-VL-8B bf16, 2× A100 40 GB (split automatically) | 4/4 ok. Load 94 s, 1.5 s per item at batch 2. About 19 GB in total (the first meta file counted GPU 0 only, 9.45 GB; fixed). |
| Muse Glimmer 30B bf16, 2× A100 40 GB | 4/4 ok. Load 418 s, 7.0 s per item at batch 4 (reasoning low, up to 512 new tokens). Peak 61.9 GB in total (30.9 + 31.0 per GPU), so it **does not fit one 40 GB GPU**. |
| Muse Glimmer 30B 4-bit (bitsandbytes), 1× A100 | Loads (537 s, 20 GB) but all 4 generations fail with `LayerNormKernelImpl not implemented for 'Byte'`. The processor returns normal float pixels (`scripts/debug_processor.py`, since removed; see git history), so the cause is the 4-bit quantization. 4-bit Muse stayed disabled. |

Rough cost, estimated from these numbers and not yet measured on real data: a Muse configuration over about 1,000 moments takes roughly 2 hours of wall time on 2 GPUs (about 4 GPU-hours), and a Qwen configuration about 25 minutes on one A100.

## Cluster behavior we hit

- **L4 partition (`g2-standard-12`):** the cloud node never booted, and the scheduler cancelled the job after 14 minutes. The A100 partitions started in 1 to 2 minutes. Prefer an A100 partition. Qwen needs about 19 GB in total, which is tight on a 24 GB L4 anyway.
- **Idle shutdown:** an interactive Jupyter node was shut down about 25 minutes in while Muse's long, disk-bound load kept GPU use near zero. Run long model loads as `sbatch` jobs, not in a Jupyter terminal. Request Jupyter with no GPUs, or cancel it when done, because idle GPUs still count against your hours.
- **YouTube:** the cluster gets video metadata but `403 Forbidden` for the downloads. Download the dev videos on a laptop, upload them to `data/mtg-ad/videos/`, and run `SKIP_DOWNLOAD=1 bash hpc/prepare_data.sh`.
- **Jupyter terminals:** a terminal can freeze while a model loads from `/scratch`. Reload the page. The job keeps running.
