# Information-value AD experiment

The research plan is in `INFORMATION_VALUE_PLAN.txt`. `AGENT_LOG.md` records
failures and verification; `EXPERIMENT_STATUS.md` records live job identities.
The unchanged latest-main baseline is `3840197`. The first completed visual/P0
development code is `6387fb1`; `8a2b542` fixes the P1 exemplar loader. The next
coverage-only revision is pinned at `5c4654247af6d9bea5064867a1bb0f0ac4420ec6`.
Its launchers are committed separately and validate that exact model-code SHA.

## Reproduction sequence

Use the authorized Burst account `csci_ga_2271-2026fa` and partition
`c12m85-a100-1`, with one A100 per bounded job. The Burst skill first checks for
an existing command session and queue; its CPU Jupyter allocation submits GPU
jobs through Slurm. All new artifacts are below
`/scratch/yy5919/pyro-information-value-20261203`.

1. Fetch the requested source into a fresh checkout. Do not modify historical
   checkouts or code used by an active job. Record the full Git SHA.
2. In the unchanged baseline checkout, use
   `configs/experiments/reframed_dev_av_v2.toml` with `PYRO_OUTPUTS` set to the
   isolated `baseline-results` directory. Run `scripts/run_experiment.py` stages
   `selector-only` and `moments` on CPU. Inspect all 10 videos' availability.
3. Submit `hpc/information_value_baseline_smoke.sbatch`; inspect four real
   outputs, GPU identity, word limits and final Slurm state before the full
   baseline `generate` stage. The full matrix has five selectors and P0/P1.
4. In the revised immutable checkout, run the following CPU preparation, then
   submit a four-candidate `facts --limit 4` GPU smoke. Inspect actual frames,
   descriptions and scalar judgments, not only process exit status.

```bash
python scripts/run_information_value.py \
  --config configs/experiments/reframed_dev_av_v2.toml \
  --output /scratch/yy5919/pyro-information-value-20261203/dev-v3 \
  --stage prepare
```

5. After a successful smoke, `--stage dev` completes the cached candidate
   descriptions and judgments, selects every condition, generates P0 and P1,
   and evaluates pre-generation placement. It reuses one loaded model across
   stages. Request failures remain explicit and are not silently regenerated.
6. For each prior, run `scripts/render_ad_piper.py` on `generations-P0.jsonl` or
   `generations-P1.jsonl`, using the pinned voice and a fresh output directory.
   Then run `scripts/finalize_information_value_tts.py --root DEV_ROOT
   --rendered TTS_ROOT/rendered.jsonl --prior P0 --output FINAL_ROOT`.
   This measures actual 1.2x WAVs and reschedules or rejects infeasible speech.
   It never changes event frames or claims semantic improvement from scheduling.
7. Run `scripts/report_information_value.py --root DEV_ROOT --output REPORT_ROOT`.
   Run `scripts/evaluate_information_captions.py --config CONFIG --root DEV_ROOT
   --input FINAL_ROOT/final.jsonl --output REPORT_ROOT/captions-P0.json` for
   fixed-denominator valid-caption placement. Optional `--bertscore` uses
   temporally matched references only and must be reported as conditional.

Changed code, configuration or inputs require a new output identity. Preserve
failed `dev-v2` artifacts. Never remove failed examples to improve a result.
The unchanged baseline's actual TTS is evaluated with
`scripts/evaluate_rendered_overlap.py`, without the new scheduler.

## Coverage-only development revision

Inspect the final state of P1 recovery job 55546 and CPU evaluation job 55547
before copying their files. Deploy model code `5c4654247af6d9bea5064867a1bb0f0ac4420ec6`
into `code-v5`. Run `hpc/import_information_visual_cache.py --source DEV_V4
--target DEV_V5`; its audited import excludes old coverage requests and requires
both parent generation files to be complete. Submit
`hpc/information_value_coverage_refine.sbatch` to the A100 partition and add
an `afterok` dependency with its actual receipt ID to the CPU evaluation script.
Record both receipts before doing anything else.

After the jobs finish, use the reporting-only audit from the latest research
branch, without modifying the immutable model checkout:

```bash
python scripts/compare_information_revisions.py \
  --before /scratch/yy5919/pyro-information-value-20261203/dev-v4 \
  --after /scratch/yy5919/pyro-information-value-20261203/dev-v5 \
  --output /scratch/yy5919/pyro-information-value-20261203/dev-v5-analysis/revision-audit.json
```

The audit verifies unchanged inputs, visual descriptions, importance and
failure status, and unchanged selection/generation for V and shared controls.
Coverage-label changes are allowed; other differences fail the audit and need
diagnosis before interpreting the intervention. A new coverage-inference error
can change candidate eligibility and will therefore be detected, not hidden.

## QA and remaining gates

`information_value_egoschema_pilot.toml` contains the original 10 pilot IDs.
Prepare with `--qa`; then run `facts` and `select`. Export through
`export_information_value_qa.py`, supplying the frozen label-free QA input file.
The exporter matches realized K across methods and recomputes uniform times
for the U control. It uses event frames without AD speech-gap constraints.
Answer with the existing `run_qa_vlm.py` and evaluate only afterward with the
original fixed-membership evaluator.

The 30-clip REFRAMED exploratory evaluation, 490 EgoSchema questions and 36
Video-MME questions remain gated by development inspection and a recorded
freeze. Their freeze files are committed and the jobs are submitted; see the current
checkpoint in `EXPERIMENT_STATUS.md` for completion evidence.
MTG retains its Revision 1.5 development/pipeline role. Human quality ratings
and member-specific manual contributions remain pending until actually supplied.

## Verification commands

```bash
python -m unittest discover -s tests -p 'test_information*.py' -v
```

Thirty-eight targeted tests pass locally and in the Burst environment.
Read the Agent Log for the real-model failure these tests initially missed.
Automatic request/importance/coverage scores are proxies; independent human
review and downstream QA are separate evidence.

## December 4 interrupted-job continuation

Job56138 was cancelled by0 after all6,951 candidate records were persisted.
The complete frozen-input and candidate-binding audit is
`video-mme-resume-facts-audit.json`; it verifies6,889 valid and62 failed records.
Orchestration1a1fd69 separates selection/export (CPU57151) from answering
(A10057157), retaining model sourceea536006 and export/report source3386d4a.
The answer job depends on successful57151 and terminal independent probe57154.
Original cancelled receipts56138 and56185 remain in accounting.

Once selection and exports exist, run `scripts/audit_information_qa_export.py`
to verify matched budgets and quantify temporal coverage lost at export.
Run `scripts/diagnose_information_value.py` for candidate scores and costs, then
`scripts/compact_information_diagnostics.py` for the committed summary.
After all answers are scored, recompute `report_information_long_qa.py` on the
downloaded inputs, predictions and evaluations and check it using
`scripts/verify_information_qa_collection.py`. Preserve archive and source hashes.


## Completed evaluations and context diagnostics

The canonical first-evaluation artifacts are under
`docs/information-value-results`. REFRAMED30, EgoSchema490 and Video-MME36
are all complete. Video-MME GPU57157 finished every answer but failed at the
final scorer import; CPU57570 scored and packaged the unchanged predictions.
The seven prediction hashes were checked before and after recovery.

The context diagnostic uses immutable source73b19e7 and output directory
`context-probe-v1` beneath the scratch base. CPU57571 and A10057578 completed
successfully. The twenty systematic cases and four known regressions are
reviewed separately; no alternative passes the development gate.

The input-order control uses immutable sourcedf18b10, worktree
`code-target-order-v1` and output directory `target-order-v1`. CPU57598 freezes
exactly the same image set; A10057599 runs only the target_last8 variant and
reuses the direct4/direct8 controls. Frozen manifest SHA256:
`778dd48a3ae993fec726c2a4d528190d150e9cefc455ffdcf54e7ac742545809`.
Use `scripts/review_information_context.py --variants direct4 direct8 target_last8`
with the unchanged contact-sheet inventory and target facts. Keep the original
chronological image positions for evidence references, even though inference
uses a different presentation order.
