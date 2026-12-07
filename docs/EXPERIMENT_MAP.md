# Experiment coverage and result map

Status: 7 December 2026. Read this map before interpreting a completion claim.
All counts below refer to frozen subsets, not the full downloaded datasets.

| Experiment | Data and coverage | Status and evidence |
| --- | --- | --- |
| Revision 1.5 local core and ablations | REFRAMED: 30 clips, ten local core cells plus two context/native-audio cells; 4,166 AD attempts. EgoSchema: three conditions × 490 questions. Video-MME: ten conditions × 36 questions. | Complete: 5,996 attempts, including explicit generation failures. [Delivery and reproduction](REVISION15_DELIVERY.md). |
| Information-value selection with joint narration scheduling | REFRAMED: 30 clips, both prompts. EgoSchema: three conditions × 490 questions. Video-MME: seven conditions × 36 questions. | Complete. [Results and per-example evidence](information-value-results/README.md). |
| Full lexical/semantic novelty/semantic coverage matrix | REFRAMED: 15 conditions × 30 clips × two prompts = 900 clip-level score rows. EgoSchema: seven conditions × 490 = 3,430 answers. Video-MME: 15 conditions × 36 = 540 answers. | Complete; 79 source bindings verified and paired statistics reconstructed. [Results](full-matrix-results/README.md). |
| Occurrence-aware and importance-weighted coverage | Same full matrix sizes as the preceding row; fixed 60-second occurrence scale. Development: 300 AD score rows and 70 pilot answers. | Development complete, without a demonstrated gain. Full inference/evaluation pending. [Current jobs, results and design](occurrence-results/README.md). |
| MTG-AD | Ten development videos preprocessed; historical GPU smoke on four U/P0 moments from one video. | Pipeline evidence only. No completed held-out MTG-AD evaluation is claimed. |
| Teammate caption-only QA | Reported EgoSchema results: U captions 295/490, V_local captions 294/490, question-only 146/490. | Teammate branch aggregates; raw scratch outputs remain unreadable to this workflow. Not included in independently verified completion totals. |

AD attempts, planned narrations, final playable narrations and clip-level score
rows are different quantities. Shared controls and identical generation requests
can be reused across matrices after provenance checks; adding the rows above
does not count unique model calls.

## What the results establish

The shared scheduler eliminates measured speech collision and narration
self-overlap in the added experiments. The complete semantic matrix does not
establish a selector advantage under its planned corrected comparisons.
Occurrence development improves some time-coverage and importance proxies but
does not establish better AD placement or QA. Full occurrence results will be
reported for every declared method, including failures and lower scores.

AD placement F1 measures agreement with professional narration timing. QA
measures answer utility of the selected frames. Neither alone establishes
description correctness, narrative importance or accessibility quality. The
current added QA matrices answer from frames; they are not caption-only QA.

## Requirements outside the completed local runs

| Requirement | Actual state |
| --- | --- |
| Second, paid API model and calibrated rubric judge | Not executed; API spending cap remains $0. |
| Human audio-event labels and detector precision/recall | No real annotations supplied. Detector-based diagnostics are available separately. |
| Sixty blinded peer comparisons | No completed ratings supplied. Agent image inspection is labeled separately. |
| Cue2Narrate baseline | Access/comparability gate remains unmet; no performance claim. |
| Learned per-superclass weights | Existing superclass variants are fixed ablations. Recorded development CV supports global signed weights only. |
| Team attribution, walkthrough and course submission | Team-owned steps; no invented contribution statements or submission claim. |

See the [requirements audit](verification/final-requirements-audit.md) for
original constraints and the [Agent Log](AGENT_LOG.md) for interventions,
failures, corrections and verification. These remaining requirements are not
additional queued GPU jobs.
