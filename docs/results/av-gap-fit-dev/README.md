# AV gap-fit check (development clips only, 7 December 2026)

Question: did tuning AV's gap-fit weight to 0 place more moments where little can
be said? Selector-only, CPU, 10 REFRAMED development clips, 95 moments selected
of 111 requested by each variant. Only AV's gap-fit weight differs between the
first two rows. A "tight" moment has room for fewer than 6 words.

| Variant | Macro F1 (±2 s) | Tight moments | Zero-room moments |
|---|---:|---:|---:|
| AV, gap fit 0.0 (frozen) | 0.4834 | 17 | 0 |
| AV, gap fit 0.5 | 0.4806 | 10 | 0 |
| A_cue (frozen) | 0.5137 | 8 | 0 |

Per clip, gap fit 0.5 against 0.0: F1 higher on 1, equal on 8, lower on 1; tight
moments fewer on 5, equal on 5, more on 0. Frozen AV and A_cue reproduce the
recorded development F1 (`docs/verification/development-cv-evidence.json`).

Reading: tuning on timing F1 alone preferred gap fit 0 for a 0.003 gain, while
that setting selected 7 more tight moments. This fits the suspected cause of AV's
extra caption failures but does not establish it: no captions were generated.
Ten clips, no significance test, and no frozen weight or test result changes.

## Provenance

- Source `0718eb33203b838fdc23eb384c7296fac76da1dd`, clean checkout; config
  `configs/experiments/reframed_dev_nonzero_tuning.toml`,
  `experiment.name="av_gap_fit_check_v2"`. Burst CPU job 63713, environment
  pg2963 `wdia-env`.
- Inputs: Yvonne's development dataset and caches, unchanged. One recorded cue
  source lived in an unreadable home folder; Yvonne copied it to
  `/scratch/yy5919/pyro-kd-derived/reframed-dev-speech-cues.json`.
  `scripts/redirect_cue_source.py` (sha256 `d20cb2ea…`, uploaded beside the
  checkout) built a pg2963-owned mirror pointing at it. All 10 records matched its
  sha256 `dcc16a0a…`.
- Raw per-clip times, word limits and scores: `av_gap_fit_check.json`; on the
  cluster under
  `/scratch/pg2963/pyro-av-gap-fit-check/experiments/av_gap_fit_check_v2/eval/`.
- The earlier `v1` run is invalid (audio cues rejected); see
  `docs/EXPERIMENT_STATUS.md`.

Reproduce, with `REFRAMED_ROOT`, `PYRO_CACHE` (the mirror) and `PYRO_OUTPUTS` set:

    python scripts/redirect_cue_source.py --bridge /scratch/yy5919/pyro-kd-derived/cache/reframed-pr22-bridge --output "$PYRO_CACHE" --old /home/yy5919/PYRO-KD/outputs/verification/reframed-dev-speech-cues.json --new /scratch/yy5919/pyro-kd-derived/reframed-dev-speech-cues.json
    python scripts/check_av_gap_fit.py --config configs/experiments/reframed_dev_nonzero_tuning.toml --set 'experiment.name="av_gap_fit_check_v2"'
