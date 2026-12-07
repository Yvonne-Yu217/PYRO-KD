# Occurrence-aware coverage experiment

Status on December 7: implementation and local validation complete; no new HPC
job submitted. The full semantic matrix from the previous branch must be
collected first. Its last verified state was running, not completed. Current
`burst sessions` returns an expired-login redirect.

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
  GPU jobs and two-hour CPU evaluation jobs. No allocation exists yet.

The original ece3428 worktree and outputs remain frozen. Resume original jobs
with their original source; this branch changes executable hashes and must
never be pointed at an old prepared output root.

## Validation and next actions

51 focused tests pass, including the new matrix through export, mechanism audit,
deterministic resume and seven-condition reporting with four corrected contrasts.
Tests check that later repeated events retain value, speech constraints still
hold, and unknown audio evidence is not converted to known coverage. Shell
syntax and whitespace checks pass. Synthetic results are not GPU evidence.

After login renewal: retrieve actual states, logs and matrix reports for GPU
59554/59555/59556 and CPU 59557/59558/59560. Diagnose failures before resuming
unfinished work. Then fetch this branch into the new immutable directory,
record its exact SHA, CPU-prepare development inputs, run an A100 development
smoke and inspect it before the full matrix. Register all receipts immediately.
Retain all methods and failures regardless of ranking. New full-test results
remain exploratory because these test sets have been inspected previously.
