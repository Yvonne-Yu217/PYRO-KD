# Why is P1 longer than P0? Development analysis, 2026-11-28

Question: P1 (guidelines plus three professional examples) has not beaten P0.
This note looks at caption **length and word-limit compliance** on development
outputs. It does not measure caption quality and runs no model.

## Inputs and provenance

- Package "REFRAMED dev P0-P1 outputs for Prajanya", dated 2026-11-28, copied
  from `/scratch/yy5919/pyro-resume-results/experiments/reframed_local_dev_pilot_v1`.
  The SHA256 of its `SHA256SUMS` file is
  `f578bf05e776f0fd5a3e858641f9c6d20eed048f3fa3106dafb888c0ca92cf38`; all 33
  listed files verified. The package is data and is not committed.
- Qwen2.5-VL-7B-Instruct (snapshot `cc594898137f460bfe9f0759e9844b3ce807cfb5`),
  temperature 0, 128 new tokens, four frames over 2 s, 30 s audio timeline,
  10 development clips, selectors U, V, A_cue, AV and O.
- The package records per-file source hashes (`config.identity.json`); it does
  not name a source commit.
- P1 examples: bundle `a51d9076...`, rebuilt locally from REFRAMED training
  annotations with a matching hash. Their texts are 9, 12 and 9 words.

## Reproduce

```bash
python scripts/compare_prior_outputs.py --baseline <P0.jsonl> --variant <P1.jsonl>   # per selector
python scripts/summarize_prior_pairs.py --generations <package>/generations           # tables below
```

The five per-selector reports reproduce the ones shipped in the package exactly.
Moments are paired by id; final rows only; complete over-budget decodes are kept;
cut-off generations are counted but not paired.

## Results

804 outputs. Outcomes: P0 353 valid, 37 over budget, 12 cut off at the token
limit; P1 352 valid, 47 over budget, 3 cut off. 387 pairs have both captions
complete.

| Per pair | P0 | P1 |
|---|---|---|
| Mean words | 23.2 | 28.5 |
| Mean sentences | 3.43 | 3.35 |
| Words per sentence | 6.8 | 8.5 |
| Over the word limit | 37 | 47 |

P1 is longer in 237 pairs, equal in 49 and shorter in 101, and longer on average
in 9 of 10 videos. Keeping one pair per (video, time), 345 pairs: 23.5 to 29.0
words, longer 217, equal 44, shorter 84.

| Word limit | Pairs | P0 words | P1 words | P0 over | P1 over |
|---|---|---|---|---|---|
| 1-8 | 74 | 4.6 | 5.4 | 37 | 47 |
| 9-15 | 41 | 7.5 | 7.7 | 0 | 0 |
| 16-30 | 36 | 10.0 | 10.4 | 0 | 0 |
| 31-60 | 51 | 16.1 | 19.0 | 0 | 0 |
| 61+ | 185 | 38.7 | 48.5 | 0 | 0 |

The 61+ band supplies 1822 of the 2057 extra words (89%).

| Selector | Pairs | Mean words P0 to P1 | Over limit P0 to P1 |
|---|---|---|---|
| U | 61 | 24.6 to 31.4 | 8 to 10 |
| V | 71 | 21.2 to 26.6 | 7 to 12 |
| A_cue | 91 | 24.5 to 28.0 | 6 to 7 |
| AV | 94 | 21.7 to 27.5 | 11 to 13 |
| O | 70 | 24.3 to 29.9 | 5 to 5 |

Captions containing a word, P0 to P1: "background" 46 to 85, "visible" 20 to 34,
"scene" 82 to 109, "appears" 28 to 42, "foreground" 2 to 5.

Example (limit 21): P0 "Explosion on mountain side." P1 "Man in cowboy hat holds
gun, looks up. Explosion erupts on rocky hillside."

## Reading

1. P1 writes **longer sentences, not more of them**.
2. The extra length sits mostly in **large budgets**; at limits of 30 words or
   fewer the mean rises by under one word.
3. **Every over-limit caption has a limit of 8 words or fewer**, for both
   prompts (P0 fails 37 of 74 there). Tiny budgets are a shared problem that P1
   makes somewhat worse.
4. **No sign of example content leaking:** none of the checked names or objects
   ("Beth", "Peter", "web", "cotton") appears; "hallway" is 19 (P0) vs 18 (P1).

Hypotheses, not established: the longer sentences resemble the 9-12 word
examples; the added spatial detail fits the guideline text ("objects and spatial
relationships"). The two are confounded in P1.

This corrects an earlier suggestion that long examples (6-25 words allowed by the
selection rule) drove the length: the frozen examples are short.

## Limits

Ten videos; selectors share videos and some moments, so pairs are not
independent. No significance test. Word matching is literal. Longer is not shown
to be worse: BERTScore/OpenCLIP were not recomputed here.

## Next: variants on development data

`P1G` (guidelines only) and `P1E` (examples only) separate the two hypotheses;
`P1S` tests a one-short-sentence instruction. It may not fix budgets of 8 or
fewer, which could need its own change.

These outputs came from the experiment pipeline, so run the variants through it.
The config's default output root belongs to another user; set your own. After the
HPC environment setup:

```bash
ARGS=(--config configs/experiments/reframed_local_dev_pilot.toml --set experiment.name=p1_variants_dev
      --set paths.output_root=/scratch/$USER/pyro-p1/experiments
      --set 'matrix.priors=["P0","P1G","P1E","P1S"]' --set 'matrix.models=["qwen"]')
python scripts/run_experiment.py "${ARGS[@]}" --stage select
python scripts/run_experiment.py "${ARGS[@]}" --stage moments
# compare each new moments/*.jsonl with the package's moments/ before using a GPU
python scripts/run_experiment.py "${ARGS[@]}" --stage generate
python scripts/summarize_prior_pairs.py --generations /scratch/$USER/pyro-p1/experiments/p1_variants_dev/generations --variant P1G
```

Repeat the last command for `P1E` and `P1S`. A plan-only run on a laptop gives the
same P0 run ids as the package; select, moments and generate have not been run.
Read access to the caches, dataset and exemplar bundle named in the config is
required. Then score text metrics with the existing evaluation before drawing
quality conclusions, and do not rerun test until the team agrees on a change.
