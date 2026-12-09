# AV gap-fit caption test (development clips only)

Plan and prediction: `docs/AV_GAP_FIT_CAPTION_PLAN.md`, written before the run.
380 captions, Qwen2.5-VL-7B (`cc594898`), 10 REFRAMED development clips, 95
moments per setting. A failure is an error or a caption over its word limit.

| Prompt | Failures, gap fit 0.0 | Failures, gap fit 0.5 | Predicted | On the 13 dropped | On the 13 added | Clips fewer / same / more |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 12 | 8 | 8 to 10 | 4 | 0 | 3 / 7 / 0 |
| P1 | 14 | 8 | 6 to 8 | 6 | 0 | 4 / 6 / 0 |

The 82 moments in both settings produced identical text, so the whole difference
comes from the 13 swapped moments. Non-budget errors (1 under P0, 2 under P1 in
each setting) are outputs that reached the 128-token limit.

Limits: 10 clips and no significance test; no caption quality ratings; timing F1
is essentially unchanged (0.483 against 0.481). Tight moments still fail at a
high rate (7 of 10 under P0, 6 of 10 under P1 at gap fit 0.5). No frozen weight
or test result changes, and using 0.5 on test now would be test-informed.

## Control against the 28 November pilot

Same 95 moments at gap fit 0.0, but a different environment (transformers
5.22.2, torch 2.15.0, two A100s): only 48 of 95 captions are word-for-word
identical under each prompt. Failure status changed on 2 moments under P0 and 3
under P1 (pilot totals 12 and 13). Compare settings within this run only. The
log also warns that `processor.__call__` kwargs belong in `processor_kwargs`.

## Provenance

Job 63976, `c24m170-a100-2`, 2 GPUs, 14 minutes of run time after 27 requeues
from nodes that did not boot; exit 0:0. Source `0718eb3` plus
`configs/experiments/reframed_dev_av_gapfit_captions.toml` (sha256 `79f1a49e...`).
Raw captions are kept out of Git: on Burst under
`/scratch/pg2963/pyro-av-gap-fit-check/experiments/reframed_dev_av_gapfit_captions_v1/`
and locally in `data/av-gap-fit-dev-captions/`. `per-moment.csv` has no text.

    python scripts/summarize_av_gap_fit_captions.py --run data/av-gap-fit-dev-captions --pilot "<pilot folder>" --out docs/results/av-gap-fit-dev/captions
