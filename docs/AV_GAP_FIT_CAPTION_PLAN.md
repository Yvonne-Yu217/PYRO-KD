# Plan: does AV's gap-fit weight change caption failures? (development only)

Status: approved and run (job 63976, completed 8 December 2026 UTC). Results:
`docs/results/av-gap-fit-dev/captions/`. Deviations: two A100s instead of one, and
the smoke test gated the full run inside the same job.

## What existing development outputs already show

From the 28 November development captions (all five selectors, Qwen2.5-VL-7B).
A failure is an output over its word limit or an error.

| Prompt | Room for under 6 words | Room for 6 words or more |
|---|---:|---:|
| P0 | 35 of 50 failed | 14 of 352 failed |
| P1 | 43 of 50 failed | 7 of 352 failed |

So tight moments fail far more often. Selectors can share a moment, so these
counts are not independent samples.

AV's 95 pilot moments are exactly the gap-fit-0 selections in
`docs/results/av-gap-fit-dev/`. Gap fit 0.5 keeps 82 of them and swaps 13. None of
the 13 new moments is tight.

## Prediction, fixed before running

| Prompt | AV failures now (of 95) | Of those, on moments that 0.5 drops | Expected with 0.5 |
|---|---:|---:|---:|
| P0 | 12 | 4 | about 8 to 10 |
| P1 | 13 | 7 | about 6 to 8 |

The expectation assumes the new moments fail about as often as other non-tight
ones. The change cannot exceed the "dropped" column, so this run can show a
direction on 10 clips, not a significant difference.

## Run

Two arms, both prompts, 380 captions: AV at gap fit 0.0 and at 0.5. Every other
setting follows `configs/experiments/reframed_local_dev_pilot.toml` (128 new
tokens, temperature 0, four frames, 30 s audio timeline, flag policy).

1. New config `configs/experiments/reframed_dev_av_gapfit_captions.toml`:
   selectors `AV` and `AV_gf05`, model `qwen` only, new experiment name, API
   omitted. Verify that the matrix accepts the second selector name.
2. CPU job: download `Qwen/Qwen2.5-VL-7B-Instruct` at revision
   `cc594898137f460bfe9f0759e9844b3ce807cfb5` into pg2963's `hf_cache`. Check
   free quota first. Record the environment's package versions.
3. CPU: `select` and `moments` with the mirrored cache and outputs in pg2963's
   scratch. Require 95 moments per arm and the gap-fit-0 times identical to the
   pilot's. Then `generate --dry-run`.
4. GPU smoke test on 4 moments, one A100; read the captions.
5. GPU job, `c12m85-a100-1`, 45-minute limit, resumable. Register the job ID in
   `docs/EXPERIMENT_STATUS.md` first.
6. Check coverage: 380 unique IDs, errors counted, none missing.

## Reading the result

- Report failures and over-budget outputs per arm and prompt, per clip, with the
  13 swapped moments listed.
- Control: compare the new gap-fit-0 outputs with the pilot's. The pilot ran in a
  different environment, so compare the two arms only within this run, and report
  how many captions differ from the pilot.
- Supports the explanation: fewer failures at 0.5 under both prompts.
- Does not support it: no reduction, or new moments failing as often as those
  removed.
- Either way, no frozen weight or test result changes. Using gap fit 0.5 on test
  now would be test-informed and must be labelled so.

## Cost

Pilot latency was about 1.2 s per caption, so 380 captions need roughly 8 minutes
of generation plus model loading: expected under 1 GPU-hour of the 300. Model
download is about 17 GB. No paid API.

## Not included

Test clips, other selectors, caption quality ratings, or retuning.
