# Development coverage correction

All numbers below use final playable captions after actual Piper TTS at 1.2x.

| Condition | P0 v4 F1 | P0 v5 F1 | P1 v4 F1 | P1 v5 F1 |
|---|---:|---:|---:|---:|
| AV-flat | 0.256 | 0.302 | 0.228 | 0.283 |
| AV-hierarchical | 0.247 | 0.273 | 0.219 | 0.255 |
| AV-no-coverage | 0.302 | 0.302 | 0.283 | 0.283 |
| AV_v2-shared | 0.312 | 0.312 | 0.296 | 0.296 |
| A_cue-shared | 0.306 | 0.306 | 0.276 | 0.276 |
| U-shared | 0.263 | 0.263 | 0.247 | 0.247 |
| V-flat | 0.302 | 0.302 | 0.283 | 0.283 |
| V-hierarchical | 0.273 | 0.273 | 0.255 | 0.255 |

The revised judge removes all 58 partial-coverage labels. Of 329 valid visual descriptions, 239 receive none and 90 unknown; seven word-limit failures remain. AV therefore matches V on these development inputs. This corrects a harmful penalty but provides no evidence of an AV advantage.

Visual facts, importance, V/shared-control selection and captions pass the coverage-only audit. Final control captions, waveform hashes, measured durations and playback times are also exactly unchanged across revisions.

All conditions have negligible numerical self-overlap (<1e-12 seconds per condition) and zero detected VAD/Whisper collision. Shorter text and lower realized K also distinguish this pipeline from the unchanged baseline. Semantic quality and human benefit remain unevaluated.

Reproduce: `python scripts/summarize_information_revision.py --artifacts outputs/information-value --output docs/information-value-results`
