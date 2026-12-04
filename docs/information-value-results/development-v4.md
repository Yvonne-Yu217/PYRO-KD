# First information-value development revision

Source: model code 8a2b542; A100 recovery job 55546 and CPU evaluation 55547 both completed 0:0. Ten REFRAMED development clips in every condition.

| Condition | Prior | Playable / selected | Final temporal F1 | Speech seconds | Detected speech collision seconds |
|---|---|---:|---:|---:|---:|
| AV-flat | P0 | 64 / 64 | 0.256 | 119.80 | 0.000 |
| AV-hierarchical | P0 | 64 / 64 | 0.247 | 120.36 | 0.000 |
| AV_v2-shared | P0 | 63 / 63 | 0.312 | 119.36 | 0.000 |
| A_cue-shared | P0 | 62 / 62 | 0.306 | 120.29 | 0.000 |
| U-shared | P0 | 57 / 57 | 0.263 | 109.44 | 0.000 |
| V-flat | P0 | 64 / 64 | 0.302 | 120.45 | 0.000 |
| V-hierarchical | P0 | 64 / 64 | 0.273 | 119.46 | 0.000 |
| AV-flat | P1 | 62 / 64 | 0.228 | 135.84 | 0.000 |
| AV-hierarchical | P1 | 62 / 64 | 0.219 | 135.77 | 0.000 |
| AV_v2-shared | P1 | 61 / 63 | 0.296 | 133.81 | 0.000 |
| A_cue-shared | P1 | 60 / 62 | 0.276 | 131.50 | 0.000 |
| U-shared | P1 | 56 / 57 | 0.247 | 124.62 | 0.000 |
| V-flat | P1 | 62 / 64 | 0.283 | 139.44 | 0.000 |
| V-hierarchical | P1 | 62 / 64 | 0.255 | 136.11 | 0.000 |

All conditions have less than 1e-12 seconds of excess narration-layer duration (floating-point residual). Each condition has a requested maximum of 111 moments across the ten clips. No failed clip is removed from temporal F1.

P0 retains all 502 selected condition rows. P1 retains 487: seven generation failures and eight measured-duration rejections. These are condition-row counts; reused captions occur in multiple conditions. AV-no-coverage is exactly V-flat and is not independent evidence.

The unchanged baseline uses longer captions and more selections. Its comparison with this pipeline combines changes in candidates, caption length and scheduling. Shared controls use the same short-caption scheduler, but retain different shortlisted candidate pools. The AV-versus-V comparison isolates the coverage penalty within the new common pool.

The initial AV penalty and hierarchical reserve do not improve development timing. A concrete music-only coverage error motivates the separately recorded v5 revision. Text quality and accessibility benefit require separate evidence.
