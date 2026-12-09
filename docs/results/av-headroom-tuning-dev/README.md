# AV re-tuning with a short-moment penalty (development only)

10 REFRAMED development clips, selection only: no captions, test clips or frozen
config change. Burst CPU job 67052, source `8702164`, 8 December 2026. Grid and
all 16 points: `tuning_AV.json`.

Objective: macro F1 at ±2 s minus 0.05 × the share of moments with room for
under 6 words. nse 0.5 and sc 1.0 except where noted.

| AV setting | F1 | Mean share of short moments |
|---|---:|---:|
| gap fit 0 (frozen) | 0.483 | 0.247 |
| gap fit 0.25 (best objective) | 0.492 | 0.231 |
| gap fit 0.5 | 0.481 | 0.180 |

- Cross-validated held-out F1 of the tuned choice is 0.481, no better than the
  frozen weights.
- Every point stays below A_cue's development F1 of 0.514.
- The differences are under 0.01 F1 on 10 clips, with no significance test.
- The frozen point and gap fit 0.5 reproduce the earlier check (0.4834, 0.4806).

Reproduce, with the environment of `../av-gap-fit-dev/README.md`:

    python scripts/tune_weights.py --config configs/experiments/reframed_dev_nonzero_tuning.toml \
      --set 'experiment.name="av_headroom_tuning_v1"' --set tuning.headroom_min_words=6 \
      --set tuning.headroom_penalty=0.05 --base AV \
      --grid '{"weights.nse": [-0.5, 0.5], "weights.sc": [0.5, 1.0], "weights.gf": [0.0, 0.25, 0.5, 1.0]}'
