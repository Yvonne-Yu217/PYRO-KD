# Added experiment: verified results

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

Video-MME resumes from6,951 audited cached facts after system cancellation.
The [resume audit](video-mme-resume-facts-audit.json) verifies6,889 valid and62
failed candidates; original cancelled jobs remain in accounting.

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

REFRAMED and full EgoSchema are complete. Video-MME selection and QA are
resuming with frozen methods and all cached candidate failures preserved.
Independent human semantic judgments remain pending.
The results here establish an operational failure mode; they do not establish
that the new selector improves semantic quality.

Artifact SHA256 values and completed job identities are in
[provenance.json](provenance.json). The original report and tables are preserved
in `../report`; these added experiments have a separate identity.
