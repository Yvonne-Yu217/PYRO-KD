# Full proposal coverage and continuation

## Completed full evaluation, collected December 7

All three full GPU jobs59554/59555/59556 and CPU evaluations59557/59558/59560
completed0:0. Remote hashes match all79 matrix-report source bindings. Local
membership and paired-statistics reconstruction passes for900 AD evaluation
rows,3,430 EgoSchema answers and540 Video-MME answers. Floating-point differences
in two Video-MME p-values are at most5.6e-17; counts, intervals and conclusions
agree. Earlier pending/running entries below document the execution history.

| Method | REFRAMED P0 F1, flat / hierarchy | Ego correct/490, flat / hierarchy | Video-MME correct/36, flat / hierarchy |
|---|---:|---:|---:|
| Lexical V | .402 / .414 |317 /314|19 /20|
| Semantic novelty V | .434 / .417 |316 /313|22 /21|
| Semantic coverage V | .430 / .420 |314 /308|20 /16|
| Lexical AV | .402 / .414 |not applicable|20 /20|
| Semantic novelty AV | .434 / .417 |not applicable|22 /20|
| Semantic coverage AV | .427 / .420 |not applicable|19 /16|
| Uniform shared/matched | .264 |319|19|
| A_cue shared | .421 |not applicable|21|
| AV_v2 shared | .450 |not applicable|20|

The primary AV coverage hierarchy is0.030 below AV_v2 in REFRAMED, with a
movie-cluster95% CI[-.077,.015] and Holm p=1.0. Coverage does not beat uniform
on EgoSchema; all three corrected tests are nonsignificant. Video-MME coverage
hierarchy loses four questions against AV_v2; this12-video result is descriptive.
Selecting a method by the largest value in this expanded table would be
post-hoc selection. P1 and all per-example results remain in the accompanying
JSON/CSV files.

Both AD priors have zero measured VAD/Whisper speech overlap. P0 schedules
4,141/4,141 planned rows; P1 schedules4,132 with nine explicit rejections.
These counts aggregate condition rows and are not unique model requests.
The safe scheduler succeeds, while content selection remains the limitation.

Verification: [accounting](full-accounting.txt), [source hashes](full-collection.json),
[local score reconstruction](full-score-verification.json), and the three
`*-matrix-report.json` files. The next prospective ablation is documented in
[the occurrence plan](../occurrence-results/README.md); its60s scale and
contrast family were committed before these full semantic scores were retrieved.

[Mechanism audits](mechanism-audit.json) find4,836/22,034 EgoSchema candidates
whose best semantic match in V coverage flat is over60seconds away. In
Video-MME the corresponding fraction is4,221/6,889. These are proxy diagnostics,
not independent counts of missed important events. Long-video AV hierarchy
reduces the mean largest gap209s to196.2s, but mean nearest-selection distance
increases24.2s to28.7s and accuracy decreases19/36 to16/36. Temporal coverage
itself has multiple definitions; quotas do not improve all of them.

The audio audit confirms that all90 unknown development labels come from
missing/generic-only evidence. The remaining239 contain retained speech/event
evidence and receive none coverage. This distinguishes sparse evidence from the
judge's conservative semantic decisions without relabeling either as ground truth.

## Earlier execution record

Status: HPC access restored; original 175-artifact audit passes. CPU preparation
59505 failed before inference on a detector-label/QA-label schema collision.
The narrow fix is source `ece342881b042b609c1677fc7c37193b950a355f`;
CPU retry 59515 completed successfully. All five dataset preparations are complete.
A100 development job 59529 completed 0:0 on an A100-SXM4 40GB after
two automatic Slurm requeues. EgoSchema pilot evaluation is complete.
Development AD synthesis/evaluation 59541 is complete. Full GPU jobs have
passed their dependency gate and are running on verified A100-SXM4 40GB nodes.
The full GPU jobs are running; their dependent CPU evaluations are queued below.
Original-table reproduction 59537 completed all 12 commands. All 51 output
hashes pass, and all 10 CSVs match the archived reproduction byte for byte. Both development datasets are now scored; full-test scores remain pending.

The user requested the whole proposal suite on December 5. The live
[Revision 1.5](https://docs.google.com/document/d/1dYGXJJ-MJxmJtZV02U4IrkQVXLPTdev9soelen7Ltyw/edit?tab=t.ickd261ntenp)
and all experiment tabs were checked against freshly fetched branches. Main is
`714cbaa`; the previous completed follow-up is `d8f2ae5`. The
[English continuation plan](../FULL_MATRIX_CONTINUATION.txt) was appended to
the Grounded Action Selection Plan tab before this implementation. A
[plain-text copy of the live Revision 1.5](proposal-revision-1.5-20261205.txt)
is retained for the coverage audit.

## Original Revision 1.5

| Requirement | Evidence/status | Remaining work |
|---|---|---|
| MTG-AD development pipeline | Ten videos preprocessed; recorded GPU smoke | Development only; proposal does not request a new full MTG test benchmark |
| REFRAMED Qwen core, U/V/A_cue/AV/O × P0/P1 | Ten cells, 30 clips, 3,398 attempts; 3,108 valid, 290 failures | 175 original artifact hashes revalidated on HPC; retain exact runs |
| Second API model, same core grid | Ten cells deferred, API cap $0 | Requires an explicit spending cap and available provider credentials |
| Eight ablation families | 31 selector configurations; context/no-context/Omni and long allocation results archived | Revalidate evidence; preserve input-budget differences |
| Development weight selection | Five-fold CV of global signed NSE, SC, GF; superclass component ablations | Full five-weight/per-superclass learned CV was not run; current live text permits hand-set superclass weights |
| EgoSchema frame QA | U/V_local/V_memory × 490, 1,470 predictions | Complete archived results |
| Video-MME frame QA | Ten conditions × 36 questions, 360 predictions | Complete archived results; some original frame budgets differ |
| Rendered speech collision/gap use | Actual Piper 1.2× renders and audits archived | Complete for original local cells |
| Reference temporal and text metrics, paired statistics | Completed tables and 175-artifact completion inventory | All 175 original remote hashes match |
| Five-axis calibrated LLM rubric | Deferred | Judge/calibration inputs and API budget are not supplied |
| Human event-detector validation | No real labels supplied | About ten labeled movie-audio clips and detector precision/recall |
| Blinded peer comparisons | No real ratings supplied | Sixty real comparisons (proposal cut list permits thirty) |
| Report, figures, slides and Agent Log | Existing artifacts | Refresh after the new complete matrix; human attribution remains team-owned |

The archived completion file explicitly says `all_proposal_complete: false`.
See [original delivery](../REVISION15_DELIVERY.md) and
[completion inventory](../verification/revision15-completion.json).
The live proposal now specifies within-REFRAMED baselines; Cue2Narrate appears
in older repo audits and is not restored as a current missing experiment.

## Added experiments

| Experiment | Complete evidence or pending matrix |
|---|---|
| Original information-value selectors | REFRAMED 30 clips with P0/P1; EgoSchema 490; Video-MME 36, all complete in [archived results](../information-value-results/README.md) |
| Context, target-order and grounded-action probes | Complete development probes, including failed gates; [grounded results](../grounded-action-results/README.md) |
| Semantic selection on unchanged direct4 facts | All five inputs prepared; both development matrices complete; full tests queued |
| Soundtrack-residual teammate branch | Read `rishabh/soundtrack-residual` at `a44bf0d`; independent rebuilt-cache results, not interchangeable with our cache |
| Caption-only QA teammate work | 58210 failed; continuation 58276 completed; output read permission missing, so scores remain unverified |

New frozen comparison: lexical novelty, semantic novelty, semantic coverage,
each crossed with V/AV and flat/original half-budget hierarchy. All use the same
cached facts and candidate grid. Semantic coverage is facility location over
normalized sentence embeddings, not a new fact extractor. The structured and
minimal-schema extractor failures remain failures.

| Dataset | Full new matrix | Expected evaluation rows |
|---|---|---:|
| REFRAMED development | 12 methods + 3 shared controls, P0/P1, 10 clips | 300 clip-condition-prior rows |
| EgoSchema pilot | 6 visual methods + U, 10 questions | 70 answers, including reused U |
| REFRAMED test | 12 methods + 3 shared controls, P0/P1, 30 clips | 900 clip-condition-prior rows |
| EgoSchema heldout | 6 visual methods + U, 490 questions | 3,430 answers, including reused U |
| Video-MME | 12 methods + U/A_cue/AV_v2, 36 questions | 540 answers, including reused controls |

These are expected coverage counts, not completed outputs or model-call counts.
Identical final-caption requests are reused only after fingerprint validation;
QA control input/prediction/provenance/image hashes are checked before reuse.
QA K is fixed from previous matched inputs before selection. No export trimming
is allowed. Shortfalls are reported; no low-utility padding or question removal.
Development checks validate execution, not a favorable ranking.

## Implementation and execution

- `configs/semantic_matrix.json`: exact sources, dataset sizes, frozen Qwen,
  primary contrast families and zero API cap.
- `src/selection/semantic_information.py`: nonnegative cosine novelty and
  facility-location marginal gain; same shared scheduler as lexical control.
- `scripts/run_semantic_matrix.py`: immutable source/fact bindings, pinned
  MiniLM embeddings, complete selection matrix and QA export.
- `scripts/run_semantic_suite.py`: prepare, GPU inference, TTS and evaluation.
- `scripts/report_semantic_matrix.py`: complete membership, score bindings,
  cluster-bootstrap intervals and Holm-adjusted planned comparisons.
- `hpc/semantic_matrix_{prepare,gpu,evaluate}.sbatch`: bounded scratch jobs.

After successful `burst sessions`, inspect the queue and reuse or launch one
authorized CPU command channel. Fetch this branch into a new immutable worktree
at `/scratch/yy5919/pyro-full-matrix-20261205/code-v2`, and write its full source
SHA to `v2-source.sha` before submitting. All three scripts assert that SHA.
Do not modify an existing inference worktree.

Run the default development pair first. `FM_DATASETS` selects later datasets:
`reframed-test`, `ego-heldout`, and `video-mme`. Prepare on CPU, inspect actual
development outputs through the complete evaluation/provenance gate, then run all
declared evaluation conditions regardless of development accuracy. The queued
full runs depend on successful development evaluation, not its score. Submit GPU scripts with explicit
`--partition c12m85-a100-1`; the Burst CLI otherwise overrides the script with
its CPU partition. Register job IDs/tags before monitoring or resubmission.

The current source has passed 44 focused unit/integration and regression tests, including a
synthetic full visual matrix and resume verification. Python compilation and
Slurm shell syntax pass. Real A100 execution and both complete development reports are verified below.

```bash
.venv-semantic-tests/bin/python -m pytest -q tests/test_semantic_information.py tests/test_semantic_matrix.py tests/test_semantic_report.py tests/test_information_value.py tests/test_information_fixed_budget.py tests/test_information_coverage.py tests/test_information_requests.py tests/test_information_pipeline.py tests/test_information_qa_export.py tests/test_information_tts_sources.py tests/test_information_reporting.py
```

Research basis: [Kaushal et al., video summarization objectives](https://arxiv.org/abs/1901.01153)
distinguishes representation/coverage from novelty and importance;
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
specifies mean pooling and 384-dimensional normalized embeddings. The encoder
revision is pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` before inference.

## Cached audio-evidence diagnostic

The frozen facts contain 329 valid/7 failed REFRAMED development candidates,
1,170 valid/10 failed test candidates, and 6,889 valid/62 failed Video-MME
candidates. Development has 239 `none` and 90 `unknown` audio-coverage labels.
The test set has 856 `none`, 312 `unknown`, and only 2 `partial`; Video-MME has
6,594 `none`, 273 `unknown`, 10 `partial`, and 12 `full`. These are model/gate
outputs, not human judgments of what a listener could infer. The AV penalty is
zero for both `none` and `unknown`, so the existing signal can change very few
candidate weights. See [bound counts](cached-fact-diagnostic.json).

The complete frozen matrix remains unchanged. It isolates selection objectives
using identical facts; it cannot establish that this nearly inactive audio
coverage estimator is accurate. Any subsequent coverage-estimator change needs
a separate development protocol and real audio/visual checks.

[Netflix's guide](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215510667-Audio-Description-Style-Guide-v2-5)
prioritizes relevant characters/actions and leaves room for dialogue, music,
effects and intentional silence. [AutoAD](https://arxiv.org/abs/2303.16899)
uses movie context, earlier AD and subtitles.
[DistinctAD](https://arxiv.org/abs/2411.18180) addresses contextual repetition
with trained context modeling and a distinctive-word loss. These motivate
separating visual repetition from soundtrack redundancy; they do not validate
our cached audio-coverage labels or demonstrate that our training-free
semantic objective matches their methods.

## Submitted execution graph

| Stage | Job | Prerequisite | Partition |
|---|---:|---|---|
| Development GPU | 59529 | Prepared inputs | c12m85-a100-1 |
| Development evaluation | 59541 | 59529 successful | n2c48m24 |
| REFRAMED full GPU | 59554 | 59541 successful | c12m85-a100-1 |
| EgoSchema full GPU | 59555 | 59541 successful | c12m85-a100-1 |
| Video-MME full GPU | 59556 | 59541 successful | c12m85-a100-1 |
| REFRAMED full evaluation | 59557 | 59554 successful | n2c48m24 |
| EgoSchema full evaluation | 59558 | 59555 successful | n2c48m24 |
| Video-MME full evaluation | 59560 | 59556 successful | n2c48m24 |

The complete-matrix/provenance gate is automatic, so cloud recovery does not
require another manual launch. Queued dependents allocate no compute while
waiting. Each full GPU job is bounded at six hours; evaluation jobs at two.
Exact submitted scripts and their hashes are archived here. An upstream failure
requires diagnosis; the full jobs use kill-on-invalid-dependency. Source remains
ece3428 for all inference/evaluation. No full-run score has been observed.

Development selection validation: all four lexical V/AV × flat/hierarchical
controls reproduce all ten old ordered selections exactly. Semantic novelty
changes seven of ten videos per allocation; semantic coverage changes eight.
Every V/AV pair remains identical on all ten development videos, consistent
with the inactive audio penalty. Generation produces 938 rows per prior; P0 has
zero generation errors and P1 has 14. Only eight clips emit captions because two
have no scheduled selections; all ten stay in the evaluation denominator.
These are execution/selection observations, not final AD quality scores.

## First completed new scores: EgoSchema pilot

| Method | Flat correct / 10 | Hierarchical correct / 10 |
|---|---:|---:|
| Lexical novelty | 7 | 8 |
| Semantic novelty | 7 | 7 |
| Semantic coverage | 8 | 9 |
| Matched uniform | 10 | 10 (same control) |

All 70 answers are valid, including the ten reused uniform predictions. The
three planned paired contrasts have Holm-adjusted p=1.0. Coverage improves
one answer over the corresponding lexical allocation in this pilot, but
uniform remains best. The 490-question evaluation remains queued; no condition
is removed or altered based on this pilot. See the bound matrix report and CSV.

## Complete REFRAMED development evaluation

All 15 conditions × 10 clips × 2 priors are scored, with both zero-selection clips
included. P0 retains 938/938 generated rows. P1 retains 909/938: 14 generation
failures and 15 measured-duration rejections. Both priors have zero detected
speech overlap; maximum excess narration-layer duration is 2.49e-14 seconds.

| Method | P0 F1 flat | P0 F1 hierarchical | P1 F1 flat | P1 F1 hierarchical |
|---|---:|---:|---:|---:|
| Lexical novelty | 0.302 | 0.273 | 0.283 | 0.255 |
| Semantic novelty | 0.276 | 0.276 | 0.243 | 0.243 |
| Semantic coverage | 0.319 | 0.316 | 0.294 | 0.291 |

V and AV are identical throughout development. AV_v2-shared scores 0.312 (P0)
and 0.296 (P1); A_cue 0.306/0.276; U 0.263/0.247. The three planned P0 paired
contrasts all have Holm p=1.0. Coverage hierarchical minus AV_v2-shared has
mean difference 0.0037, 95% bootstrap interval [-0.0722, 0.0796]. Conditional
BERTScore uses different matched sets and shows no established quality gain.
Exact paired statistics reproduce locally from the downloaded score rows;
all score-file hashes match the matrix report. See the CSV and verification JSON.

Owned command allocation 59496 ended independently of the batch jobs. Login,
queue and OOD file downloads still work; no replacement allocation or new
credential import is needed for current monitoring. The main branch remains
714cbaa and teammate soundtrack-residual remains a44bf0d on the latest check.
