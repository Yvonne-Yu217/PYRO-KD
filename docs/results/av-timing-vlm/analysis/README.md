# Where AV_v2 and A_cue differ (Dec 20)

Post-hoc and exploratory: done after the test results were known, and used for no tuning. Script:
`av_vs_audio_picks.py`; numbers: `av_vs_audio_picks_summary.json`. Full outputs with per-clip values and the job
script are on Burst in `$SR_ROOT/avdiff-20261220/`. All picks use the 1 s delay (T11).

Checks: recomputed F1 equals the official B0 value for every test clip and both selectors (the script stops on a
mismatch); the tuning baselines match Stage A.

## 1. The gain comes from vision, not from the headroom penalty (tuning sets only)

AV_v2 also differs from A_cue in a penalty on tight gaps and in its diversity term, so its lead alone does not show
that vision helps. Removing one part at a time (selection F1, clustered bootstrap 95% CI, unadjusted Wilcoxon p):

| contrast | MTG-AD tuning (93) | REFRAMED tuning, train + val (266 clips, 102 movies) |
|---|---|---|
| AV_v2 - A_cue | +0.033 [0.012, 0.054], p = 0.002 | +0.012 [0.001, 0.025], p = 0.15 |
| AV_v2 - AV_v2 without vision | **+0.028 [0.008, 0.048], p = 0.005** | **+0.016 [0.004, 0.028], p = 0.023** |
| AV_v2 without vision - A_cue | +0.005 [-0.001, 0.012], p = 0.21 | -0.003 [-0.008, 0.002], p = 0.07 |

Removing the headroom penalty changes F1 by 0.001 or less on every tuning set. The REFRAMED gain is in the train
clips (+0.021); on the 83 validation clips (10 movies) it is +0.004 [-0.015, 0.024].

## 2. Where the picks differ (frozen test picks)

| | MTG-AD (99) | Test B (174) | REFRAMED test-v2 (61) |
|---|---|---|---|
| picks shared (within 0.5 s) | 61% | 62% | 64% |
| AV-only picks in a pause A_cue also picked | 94% | 91% | 89% |
| hit rate, AV-only picks | 0.462 | 0.437 | 0.522 |
| hit rate, A_cue-only picks | 0.362 | 0.396 | 0.537 |
| difference [95% CI] | **+0.100 [0.045, 0.155]** | +0.041 [-0.002, 0.084] | -0.015 [-0.087, 0.071] |

Both selectors choose nearly the same pauses. Vision changes *when inside a long pause* to speak. On MTG-AD the whole
advantage is in pauses of 10 s or more (0.467 vs 0.355).

Why the tie on test-v2: A_cue's fallback picks (grid points with no audio event) already hit 0.568 there, against 0.351
on MTG-AD and 0.384 on Test B, and AV's visual picks hit 0.556, so there is little left to gain. This describes the
tie; it is not a tested cause, and test-v2 has only 10 movies.

No clip type explains the result consistently. On MTG-AD and Test B the gain is largest in the third of clips with most
time in long pauses (+0.057 and +0.037, both CIs above 0), but not on test-v2 (-0.008). Shot-cut rate, speech share and
AD rate show no consistent pattern. These are many small subgroups.

## 3. Human AD starts that both selectors miss

| cause | MTG-AD (881 missed of 1861) | Test B (1065 of 2232) | test-v2 (546 of 1089) |
|---|---|---|---|
| pause was picked, but at another time | **75%** | **63%** | **61%** |
| pause was not picked | 15% | 20% | 20% |
| no usable pause there (speech or too short) | 7% | 14% | 15% |
| a pick was near but matched another AD | 2% | 3% | 4% |
| no candidate near | <1% | <1% | <1% |

Candidate generation is not the bottleneck: choosing the right moment inside long pauses is. With the same number of
picks, a perfect ranking of the existing candidates would reach at most 0.71 to 0.75 F1, against 0.45 to 0.48 now
(optimistic: ignores the minimum spacing). Some misses are unavoidable because there are more human AD starts than picks.
