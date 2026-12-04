# Reproduced latest-main baseline development results

Source: main 3840197. Ten REFRAMED development clips. GPU job 55320 and CPU evaluation job 55393 completed with exit 0:0.

| Selector | Prompt | Valid / prepared | Temporal F1 | Speech seconds | Excess narration-layer seconds | Detected speech collision seconds |
|---|---|---:|---:|---:|---:|---:|
| U | P0 | 54 / 66 | 0.223 | 464.46 | 65.85 | 0.039 |
| U | P1 | 56 / 66 | 0.219 | 675.36 | 195.03 | 0.000 |
| V | P0 | 66 / 75 | 0.291 | 489.85 | 153.52 | 0.435 |
| V | P1 | 63 / 75 | 0.292 | 655.05 | 261.64 | 0.374 |
| A_cue | P0 | 86 / 95 | 0.481 | 689.29 | 221.73 | 0.000 |
| A_cue | P1 | 88 / 95 | 0.510 | 871.02 | 334.83 | 0.000 |
| AV | P0 | 88 / 95 | 0.480 | 644.75 | 193.88 | 0.243 |
| AV | P1 | 87 / 95 | 0.500 | 876.48 | 340.04 | 0.049 |
| O | P0 | 65 / 71 | 0.626 | 495.73 | 105.18 | 0.026 |
| O | P1 | 66 / 71 | 0.631 | 666.78 | 184.28 | 0.602 |

All 804 prepared IDs are present; 85 outputs fail. Temporal F1 retains all ten clips. The V and O conditions each contain one clip with no prepared moments; valid descriptions can also be absent after generation failure.

Excess narration-layer duration is summed rendered duration minus its timeline union. It counts additional simultaneous voices and differs from the duration of the timeline with any overlap. Speech collision is measured against validated detector tracks, not human speech annotations.

These results reproduce a known scheduling weakness of the historical system: individually feasible descriptions can overlap each other. They do not establish semantic quality or a benefit for the new selector.
