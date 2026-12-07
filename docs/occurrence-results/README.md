# Occurrence-aware coverage experiment

Status at 21:24 UTC on December 7: the previous full semantic matrix and
new occurrence development matrix are complete and verified. Occurrence full QA preparation is complete; A100
inference/evaluation remains pending. The development revision does not show
a reliable gain. Immutable scientific source is 068d670; execution adapters
have separate recorded hashes. The ten-page checkpoint report is available
in [report-checkpoint.pdf](report-checkpoint.pdf).

[Prospective proposal](https://docs.google.com/document/d/1dYGXJJ-MJxmJtZV02U4IrkQVXLPTdev9soelen7Ltyw/edit?tab=t.m3viz5p11ine)
was written and read back before implementation. The exact text is preserved
in [OCCURRENCE_PLAN.txt](../OCCURRENCE_PLAN.txt).

## Design

Global semantic coverage discounts the same description throughout the whole
video. The new occurrence kernel is
`max(0, cosine(i,j)) * exp(-abs(time_i-time_j)/60)`.
Facility-location coverage uses this kernel instead of global cosine. A
separate ablation weights each represented candidate by cached importance/3.
The 60-second scale is fixed from the existing segmentation scale, not tuned
against held-out results. Audio discounts retain their existing semantics.

Compare global coverage, occurrence coverage, and weighted occurrence coverage
under flat and half-budget hierarchical allocation. Audio-bearing datasets
cross V and AV; EgoSchema has V only. U, A_cue and AV_v2 controls are preserved.
P0/P1, budgets, timing constraints, facts and frozen models are unchanged.

Full declared sizes are 300 development AD rows, 70 pilot QA answers, 900 test
AD rows, 3,430 held-out EgoSchema answers and 540 Video-MME answers, including
controls. These are expected coverage counts, not completed results.

## Implementation

- `src/selection/occurrence_information.py`: time-sensitive coverage and the
  separate importance-weighted variant.
- `configs/occurrence_matrix.json`: frozen datasets, objective policy, four
  planned contrasts per dataset family, and zero API budget.
- `scripts/run_semantic_suite.py --config configs/occurrence_matrix.json`:
  input preparation, A100 embedding/selection/QA or caption generation, measured
  TTS playback, evaluation, and paired reporting through the shared pipeline.
- `scripts/audit_selection_mechanisms.py`: label-free evidence availability,
  V/AV equality, temporal coverage, distant semantic matches, and importance
  distributions. One report per video keeps transfers bounded.
- `hpc/occurrence_matrix_{prepare,gpu,evaluate}.sbatch`: new immutable
  `/scratch/yy5919/pyro-occurrence-20261207/code-v1` and `results-v1`; six-hour
  GPU jobs and two-hour CPU evaluation jobs. Receipts are in job-receipts.json.

The original ece3428 worktree and outputs remain frozen. Resume original jobs
with their original source; this branch changes executable hashes and must
never be pointed at an old prepared output root.

## Validation and next actions

51 focused tests pass, including the new matrix through export, mechanism audit,
deterministic resume and seven-condition reporting with four corrected contrasts.
Tests check that later repeated events retain value, speech constraints still
hold, and unknown audio evidence is not converted to known coverage. Shell
syntax and whitespace checks pass. Synthetic results are not GPU evidence.

The previous full matrix has been collected; see ../full-matrix-results.
The real development GPU and CPU evaluation are complete. The full occurrence
matrix has been submitted with immutable source 068d670; see job-receipts.json.
Retain all methods and failures regardless of ranking. New full-test results
remain exploratory because these test sets have been inspected previously.

## Development results, 7 December 2026

| Method | REFRAMED P0 F1, flat / hierarchy | Ego pilot correct, flat / hierarchy |
| --- | --- | --- |
| Global coverage | 0.319 / 0.316 | 8 / 9 |
| Occurrence coverage | 0.279 / 0.287 | 9 / 9 |
| Importance-weighted occurrence | 0.282 / 0.274 | 8 / 8 |
| AV_v2-shared | 0.312 | not applicable |
| Uniform | 0.263 | 10 |

Ego denominators are ten questions. REFRAMED has ten clips. V and AV remain
identical on this development set. No planned Holm-adjusted contrast is
significant. The proposed revision has no demonstrated development advantage.

[All four planned paired contrasts](figures/development-contrasts.png) show
pointwise bootstrap intervals and within-family Holm p-values. The figure
script validates contrast identities against the frozen configuration and
records the exact report hashes. It can render full results once available.

All 300 AD clip/condition/prior score rows and 70 pilot answers are present.
P0 retains 926/926 planned narrations. P1 retains 897/926: 14 empty/word-budget
failures and 15 measured-TTS scheduling rejections. Both priors have zero
measured speech collision and numerical self-overlap below 1e-12 seconds.
Shared controls exactly reproduce 140 prior AD score rows and 30 pilot answer
rows. All eight declared development contrasts reproduce locally:

```bash
python3 scripts/verify_occurrence_scores.py --datasets reframed-dev ego-pilot \
  --output docs/occurrence-results/development-reproduction.json
```

The download manifest checks 29 bounded artifacts. Remote collection now
verifies all 31 report source bindings and all 20 per-video mechanism audits;
per-example score reconstruction is complete.
Question inputs and raw predictions are retained in ignored local outputs and
scratch. The tracked evaluations contain IDs, decisions, metrics and hashes.

Current full graph: CPU cached QA preparation 63612; A100 worker array 63660;
REFRAMED A100 63526; REFRAMED CPU evaluation 63530; QA CPU evaluation 63661;
final verification/collection 63668. Exact scripts and receipts are retained.
The earlier unstarted QA dependency chain was cancelled after Slurm rejected
an in-place dependency change. Original IDs 63518, 63524, 63532 and 63566
remain in the provenance record. No model output was discarded. The rejected
48GB CPU request 63529 ran zero seconds; replacement CPU work requests 16GB.

All 20 development embedding arrays are byte-identical to the previous encoder
run. The integrity-tested adapter checks candidate order, descriptions, model,
pooling, source freezes and file hashes before reuse. CPU63612 uses the same
frozen selector/export code; all question answering stays on A100. The final
collector independently verifies every reused full-set array. No candidate,
model, question, budget, objective or comparison changed.

The [development error-propagation case](development-error-propagation-case.json)
connects a selected score-3 description to a previously inspected grounding
error and the final caption's omission. Weighting improves the model's own
importance proxy but can promote an inaccurate representation. This is one
known regression inspected by the agent, not a human evaluation or error rate.

CPU collector 63668 runs after the two full evaluators end, checks all bound
source hashes, and packages score artifacts within the transfer limit. Its
collection manifest reports missing or mismatched artifacts as failures.


CPU preparation63612 completed. The [manifest verification](full-preparation-verification.json)
confirms3,430 EgoSchema and540 Video-MME question-condition inputs, zero budget
shortfalls/export deletions, and502 byte-identical reused encoder arrays. A100
array63660 has passed its afterok gate and is in cloud startup. No new full-test
score is available at this checkpoint.
