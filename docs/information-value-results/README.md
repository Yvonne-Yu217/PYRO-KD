# Added experiment: verified development evidence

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
by [the freeze record](freeze-ego-v6.json). New held-out results are pending.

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

The method is frozen and the planned exploratory test and full QA jobs are
running or dependency-queued. The completed ten-question EgoSchema pilot is
reported above. Independent human semantic judgments remain pending.
The results here establish an operational failure mode; they do not establish
that the new selector improves semantic quality.

Artifact SHA256 values and completed job identities are in
[provenance.json](provenance.json). The original report and tables are preserved
in `../report`; these added experiments have a separate identity.
