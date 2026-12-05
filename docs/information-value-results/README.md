# Added experiment: verified results

[Read the complete results report, including the Agent Log](../../output/pdf/information-value-report.pdf).

The frozen REFRAMED evaluation is complete on all 30 clips from ten movies.
[Final metrics](reframed-test-summary.json) bind the ten downloaded scoring and
measured-speech files; [per-video rows](reframed-test-per-video.csv) retain every
planned clip. Both priors have zero detected speech collision and negligible
numerical narration self-overlap.

| Shared-scheduler condition | P0 temporal F1 | P1 temporal F1 | P0 valid captions |
| --- | ---: | ---: | ---: |
| Uniform | 0.264 | 0.264 | 227 |
| Audio cue | 0.421 | 0.421 | 275 |
| Teammate AV_v2 | 0.450 | 0.450 | 277 |
| V-flat / AV-flat | 0.402 | 0.394 | 280 |
| V-hierarchical / AV-hierarchical | 0.414 | 0.405 | 280 |

The P0 hierarchical-minus-flat difference is 0.0111, with movie-bootstrap
95% interval [-0.0111, 0.0340] and Holm-adjusted p=0.902. AV-flat minus the
teammate control is -0.0474, interval [-0.1204, 0.0158], adjusted p=0.902.
These comparisons do not establish a selector improvement. The
[coverage audit](reframed-test-coverage-audit.json) verifies identical ordered
AV/V selections on all thirty clips: neither of the two partial-coverage
candidates was selected. Conditional BERTScore uses different temporal matches
and is not a whole-video semantic-quality estimate.

The [full EgoSchema evaluation](ego-heldout-paired.json) is complete: matched
uniform sampling scores319/490 (65.10%), V-flat317/490 (64.69%) and
V-hierarchical314/490 (64.08%). All1,470 answers are valid and all three
Holm-adjusted paired p-values are1.00. Every condition uses29,200 frames.
[Per-question results](ego-heldout-per-question.csv) preserve every score, answer
index, model output and frame budget. [Local collection verification](ego-heldout-collection-verification.json)
reproduces scores, source hashes and paired statistics. The
[candidate diagnostics](ego-heldout-diagnostics-summary.json) retain22,034 valid
candidates and16 failures, with identical flat/hierarchical sets on126/490
videos and mean Jaccard0.800.

The [Video-MME evaluation](video-mme-paired.json) is complete on all36 questions
from12 videos. All252 answers are valid, at15,108 frames per condition.

| Condition | Correct | Accuracy |
| --- | ---: | ---: |
| Uniform matched | 19/36 | 52.78% |
| V-flat | 19/36 | 52.78% |
| V-hierarchical | 21/36 | 58.33% |
| AV-flat | 20/36 | 55.56% |
| AV-hierarchical | 21/36 | 58.33% |
| Audio cue shared | 21/36 | 58.33% |
| Teammate AV_v2 shared | 20/36 | 55.56% |

All three planned video-clustered comparisons have Holm-adjusted p=1.00.
[Per-question rows](video-mme-per-question.csv),
[collection verification](video-mme-collection-verification.json) and
[download verification](video-mme-download-verification.json) bind the scores
to the frozen predictions and inputs. The7-condition,12-video subset is descriptive.

The [export audit](video-mme-export-audit.json) identifies a design limitation:
matching K after selection removes1,055 of2,314 moments from each new selector.
Both hierarchical variants lose previously occupied minute bins in6/12 videos;
both flat variants lose bins in8/12. Uniform covers33.92 minute bins per video
on average, versus32.67 for hierarchical and31.25 for flat. The next method
must determine common K before selection to preserve its coverage decisions.
The [candidate audit](video-mme-diagnostics-summary.json) finds only22 partial/full
audio-coverage labels among6,889 valid candidates. Pre-export AV/V mean Jaccard
is0.994 for flat and0.986 for hierarchical; audio changes very few selections.

The [resume audit](video-mme-resume-facts-audit.json) verifies all6,951 cached
candidate records, including62 failures. GPU57157 completed inference but failed
at scoring because the base environment lacked pyarrow. CPU57570 reused all
predictions unchanged and completed scoring, auditing and packaging0:0.
[First-evaluation accounting](compute-accounting-phase1.json) retains28 batch
jobs, including failures and cancellations:9.72 allocated GPU-hours.

The [coverage-only revision](development-coverage-revision.md) removes 58
unsupported partial-coverage labels. AV-flat's final P0 temporal F1 improves
from 0.256 to 0.302 and becomes identical to V-flat. AV_v2-shared remains
0.312; these development results do not demonstrate superiority. The
[machine-readable evidence](development-coverage-revision.json) preserves
both revisions, source hashes and 12 exact final-control TTS checks.

![Coverage correction](development-coverage-revision.png)

The [four-case generation probe](generation-probe-review.json) was inspected
against all sixteen source frames. Passing a tentative description retained
content but also copied unsupported details, so this prompt change was not
adopted. These are agent observations, not human quality ratings.

The [matched-budget EgoSchema pilot](ego-pilot-paired.json) has 30 valid answers:
U 10/10, V-flat 7/10, V-hierarchical 8/10, all at 60 frames/question. All three
Holm-adjusted tests are nonsignificant. The full 490-question method is bound
by [the freeze record](freeze-ego-v6.json). Full evaluation results are reported above.

[Conditional text metrics](development-conditional-text.json) retain match
counts and the exact BERTScore signature. Different selections induce different
matched caption sets, so these scores do not measure whole-video quality.

The latest-main baseline reproduction completed on one A100. Its measured
narration durations show that avoiding dialogue does not prevent descriptions
from overlapping one another. AV_v2/P0 has 193.878 excess narration-layer seconds
across ten development clips, despite only 0.243 seconds of detected speech
collision. The [full table](baseline-results.md) includes both prompt priors,
all five selectors, failures and denominators.

![Measured overlapping descriptions](baseline-overlap-example.png)

In this example, two individually dialogue-free descriptions overlap for 7.62
seconds. The [timing JSON](baseline-overlap-example.json) binds measured intervals
to waveform and source hashes. Regenerate the figure with
`scripts/plot_narration_overlap_example.py`. The [PDF](baseline-overlap-example.pdf)
can be included in the class report. This reproduces the scheduling limitation
already identified in the historical report.

The first new-method development run produced 336 candidate records, with
329 valid visual descriptions and seven word-limit failures. All 502 P0
condition rows completed, but the job failed before P1 inference because its
exemplar loader expected the wrong schema. Recovery completed successfully
using the existing provenance-aware loader and verified cached visual/P0 calls.
The [v4 table](development-v4.md) reports final measured-duration results for
both priors, including generation failures and scheduling rejections.

The initial audio-coverage penalty reduced pre-generation timing F1 from
0.311 for V-flat to 0.256 for AV-flat. AV-hierarchical scored 0.247. These are
development diagnostics, not final playable-caption scores. One inspected
judgment treated a Music label as partial evidence for a visible bodily action.
The completed revision requires concrete same-content audio evidence and reuses
the visual and importance inference. GPU 56019 and dependent CPU evaluation
and control audit 56020 completed successfully; their results lead this page.

REFRAMED, full EgoSchema and the Video-MME diagnostic are complete. A separate
[development context probe](../INFORMATION_CONTEXT_REVIEW.md) now tests visual
evidence quality before further selector changes. The completed
[24-case review](context-probe-review.json) and
[summary](context-probe-review-summary.json) retain every case. On the20
systematic windows, direct8 has1 gain/11 losses, dense4 has3/8 and dense8
has2/14 relative to direct4. Unsupported-assertion cases rise from6 to12,8
and12, respectively. None passes the frozen development gate. The4 known
regressions remain separate. The completed
[same-image target-order control](target-order-review-summary.json) has2 gain
cases and9 losses (1 mixed), with11 unsupported-assertion cases versus6 for
direct4 and zero generation failures. It also fails the unchanged gate.
[All24 detailed reviews](target-order-review.json) reuse the original target
facts and direct4/direct8 reviews unchanged. Against chronological direct8,
the [diagnostic comparison](target-order-diagnostic.json) finds6 gains and2
losses on the20 systematic cases. Better target presentation repairs some
errors, but does not establish an improvement over the original4-frame input.
No held-out rerun uses these unsuccessful variants.

[Current batch accounting](compute-accounting.json) verifies37 terminal jobs:
9.95 allocated GPU-hours and168.32 CPU-hours, retaining failures and restart
counts. Temporary command allocations and historical caching are excluded.
All24 new captions and48 cached controls are preserved in
[target-order-results.json](target-order-results.json); request fingerprints
and the manifest are bound by [download verification](target-order-download-verification.json).
Independent human semantic judgments remain pending.
The results here establish an operational failure mode; they do not establish
that the new selector improves semantic quality.

Artifact SHA256 values and completed job identities are in
[provenance.json](provenance.json). The original report and tables are preserved
in `../report`; these added experiments have a separate identity.

## Budget and coverage follow-up

The [budget-only geometry control](budget-control-geometry.json) is complete.
It reproduces the original selections, fixes common K before selection and
exports every selected moment. All ten pilot videos retain identical evidence.
On the twelve long videos, hierarchical mean occupied minute bins increase
from 32.67 to 33.00, but video 604 drops from ten bins to nine. This fails the
predeclared requirement that no video's hierarchical bin count decrease, so
this control receives no new QA inference. Flat, uniform and audio controls
retain byte-identical evidence and predictions.

The failure exposes a second mechanism: when the half-budget reserve is smaller
than the number of equal-duration bins, largest-remainder ties favor early bins.
A separately frozen coverage-first revision reserves one per eligible bin when
possible, otherwise spreading K reserved bins across the full temporal order,
then spends remaining slots globally. Importance, novelty and audio penalties
are unchanged. The new [long-video geometry](coverage-first-geometry.json) passes: mean coverage
is 34.25 minute bins, with six videos improving and six unchanged. The
[pilot geometry](coverage-first-pilot-geometry.json) also passes.

The completed [pilot gate](coverage-first-pilot-gate.json) fails: the revision
scores **7/10**, versus the original hierarchy's **8/10**, with ten valid
answers, no gains and one regression. A100 job 57761 completed 0:0 in249seconds;
CPU57763 records the [deliberate long-inference skip](coverage-first-long-inference-skipped.json).
No repeated long-video or490-question evaluation uses this failed revision.
[Independent rescoring](coverage-first-collection-verification.json) and
[all ten per-question rows](coverage-first-pilot-per-question.csv) preserve the result.

The [case audit](coverage-first-pilot-audit.json) finds five changed input sets
and one answer change. In the regression, a66-second window is replaced with
a42-second window, while56/60 frames and all three minute bins stay unchanged.
The answer changes from organizing kitchen items to cleaning the kitchen.
Agent inspection of all eight changed frames shows object handling in both
windows; neither establishes wiping or washing. This does not identify a unique
lost decisive action. Every selected fact in this case has maximum importance3,
so lexical novelty and reservation order drive the choice. Improved temporal
coverage has not established improved action-information preservation.

The next semantic hypothesis is grounded actor-action-object facts and supported
state changes, with redundancy measured by conveyed information across the
sequence. Audio-only selection estimates narration opportunities and unresolved
audio cues; audiovisual selection discounts only facts already conveyed by the
soundtrack. Representation, semantic redundancy and audio coverage require
separate development ablations. No GPU experiment for this hypothesis is running.

![Per-video coverage at fixed budgets](budget-coverage.png)
