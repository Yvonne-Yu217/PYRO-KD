# Caption-based QA

Status (2026-11-30): **code and synthetic tests only.** No real captions, answers
or scores exist. The settings are proposed defaults that the team has not confirmed:
`configs/egoschema_caption_qa_plan.json` is a plan, not a frozen protocol.

Each question is answered from the AD captions already written for one selector,
with no frames. The stage selects no moments and writes no captions. Frame QA and its
prompt are unchanged. This is an extension to the proposal and was added after the
frame-QA scores were known, so describe its results as exploratory.

## Design

- **Same moments and frames.** `scripts/build_caption_moments.py` copies the selected
  times and 4-frame windows from the frozen frame-QA inputs; nothing is reselected.
- **Captions** come from `scripts/run_ad_vlm.py`: P0, no audio context, temperature 0,
  and the frame size frame QA used (768 px for EgoSchema, 224 px for Video-MME long).
- **Word budget.** EgoSchema is silent, so every moment gets the existing 15-word
  unknown-gap fallback. Other datasets need current VAD features; zero-word moments
  are skipped and recorded.
- **Failed captions** (over budget or cut off) are dropped and counted.
  `--over-budget truncate` cuts over-budget captions to their limit instead. Choose
  one before held-out inference. Cut-off captions are always dropped.
- **Unfinished captions** (missing, a retryable error, or cut off under a smaller token
  cap than planned) stop the build.
- **Same pixels.** The caption run and the frame-QA run must have recorded the same
  SHA-256 for every caption frame, at the same frame size.
- **Bound reports.** The summary and the paired export accept a caption or question-only
  score only if its predictions came from that condition's exact QA input file. The
  frame baseline must be the run whose pixels were checked.
  Scores must be of the current prediction file: after any retry, score again into a
  new file. The frame baseline must score the predictions present when step 3 ran.
- **No retrieval.** All captions are shown in time order. `check_qa_processor.py`
  reports token counts; add retrieval only if a video does not fit.
- **Question-only baseline** (`--evidence none`): question and options, nothing else.
  It shows what the model gets right without the video.
- **Denominator.** A video without captions is recorded in the input report and its
  questions are not sent. The evaluators still count them as incorrect, report
  `complete: false` and exit 1, which is expected in that case.
- **Scoring** uses the existing evaluators, paired export and Holm analysis, by video.

## Comparisons (`configs/egoschema_caption_qa_comparisons.json`)

1. U captions minus U frames
2. U captions minus question-only
3. V_local captions minus U captions

EgoSchema has no audio, so A_cue and AV cannot run there. On Video-MME long (12 videos,
36 questions) the builders also accept A_cue and AV inputs prepared without audio
context, but that set is too small for more than a descriptive result, and selectors
differ in how many moments they have. Caption counts are reported next to accuracy;
they are not controlled.

## Defaults

All are proposals. "Change with" is the flag or file to edit if the team decides otherwise.

| Setting | Default | Change with |
|---|---|---|
| Purpose | exploratory extension; appendix | plan config `status`, `scope` |
| Dataset | EgoSchema: 10 pilot questions, then 490 held-out | `--frame-inputs`, `--split` |
| Caption sources | U and V_local | `--frame-inputs` |
| Baseline | question-only | `--evidence none` |
| Moments and frames | copied from frozen frame QA: 4 frames over 2 s, 5 per minute | not configurable |
| Caption model | Qwen2.5-VL-7B-Instruct, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` | `--model`, `--expected-model` |
| Answering model | the same snapshot | `run_qa_vlm.py --model` |
| Prompt prior | P0 | fixed (`REQUIRED_SETTINGS` in `build_caption_qa_inputs.py`) |
| Audio context in captions and QA | none | fixed (same place) |
| Temperature | 0 | fixed |
| Frame size | 768 px on EgoSchema, 224 px on Video-MME | `--max-side`, `--expected-max-side` |
| Caption length | 15 words on EgoSchema; `floor(gap x 3)` from VAD elsewhere | `--fallback-words`; `--word-budget` |
| Over-limit captions | dropped and counted | `--over-budget truncate` |
| Cut-off captions | dropped and counted | fixed |
| Word-budget repair retries | 0 | fixed (`REQUIRED_SETTINGS`) |
| Caption tokens / answer tokens | 128 / 16 | `--max-new-tokens`, `--expected-max-new-tokens` |
| Caption retrieval | off; every caption shown in time order | not implemented |
| Answer parsing | one standalone letter; anything else is incorrect | not configurable |
| Denominator | every frozen question; skipped, invalid and failed count incorrect | not configurable |
| Comparisons | the three listed above, Holm, by video, 10,000 resamples, seed 0 | comparisons config |

## Running it

Work from the repository root on the cluster, after the setup in `hpc/README.md`.
GPU steps are submitted as jobs; CPU steps run in a CPU session.

### 0. Set paths

```bash
source hpc/config.sh
export QA=<directory holding the frozen frame-QA inputs>
export ANSWERS=<EgoSchema label file>           # used only in step 7
export MODEL=<path of the pinned Qwen2.5-VL-7B snapshot>
export FRAME_PREDS=<directory holding the frame-QA predictions and their .provenance.json files>
export PUBLISHED_U=<published U evaluation JSON>   # used only in step 8
export SPLIT=pilot                              # later: heldout
export OUT=<a new output directory>/$SPLIT
mkdir -p "$OUT" logs
GPU="--account=$ACCOUNT --partition=c12m85-a100-1 --gres=gpu:1"
```

Link or copy the two frame-QA inputs to fixed names (`docs/RESULTS_REPRODUCTION.md`
says where they are published):

```bash
for C in U V_local; do ln -s "$QA/egoschema-$SPLIT-$C-v1.jsonl" "$OUT/$C-frames.jsonl"; done
sha256sum "$OUT"/*-frames.jsonl
```

The held-out hashes must be (from `docs/verification/revision15-completion.json`):

- U `8842c13b83452df42cd868f6dc6e332d20384a67c0e3c0235ef607548ecb1b18`
- V_local `9b63ff995472e41a9315d89139158c4618a238f172042d24f2ddcfee9f81de6e`

The pilot file names may differ; adjust the link. If pilot inputs no longer exist,
rebuild them with `scripts/build_egoschema_qa_inputs.py --split pilot`.
You need read access to the frame files named inside these inputs.

### 1. Moments (CPU)

```bash
for C in U V_local; do
  in_env ro "python scripts/build_caption_moments.py --frame-inputs $OUT/$C-frames.jsonl --word-budget no-audio --output $OUT/$C-moments.jsonl"
done
```

### 2. Captions (GPU, resumable)

Smoke-test first by adding `--limit 4`; the full run then continues from it.
Request about 5 hours for a held-out selector.

```bash
for C in U V_local; do
  sbatch $GPU --time=05:00:00 hpc/slurm/stage.sbatch python scripts/run_ad_vlm.py --model "$MODEL" \
    --input "$OUT/$C-moments.jsonl" --output "$OUT/$C-captions.jsonl" --prior P0 --audio-context none \
    --max-side 768 --max-new-tokens 128 --batch-size 1 --attn-impl sdpa
done
```

If a job stops early, submit the same command again.

### 3. QA inputs (CPU)

```bash
for C in U V_local; do
  in_env ro "python scripts/build_caption_qa_inputs.py --evidence captions --frame-inputs $OUT/$C-frames.jsonl --moments $OUT/$C-moments.jsonl --captions $OUT/$C-captions.jsonl --expected-model $MODEL --expected-max-side 768 --expected-max-new-tokens 128 --frame-predictions $FRAME_PREDS/$C.jsonl --output $OUT/$C-captions-qa.jsonl"
done
in_env ro "python scripts/build_caption_qa_inputs.py --evidence none --frame-inputs $OUT/U-frames.jsonl --output $OUT/question-only-qa.jsonl"
```

`FRAME_PREDS` must match `SPLIT`. The held-out predictions are listed in
`configs/egoschema_qa_frozen.json`; adjust the file name if the pilot ones differ.

"captions are missing or retryable" means step 2 has not finished at 128 tokens:
resubmit it. "did not read the same pixels" means a frame changed after frame QA ran.

### 4. Text-only check (CPU, no weights) — do this before any answers

In review, the pinned Qwen processor encoded both text-only modes with zero images on
CPU. The model itself has not been run on them.

```bash
for N in U-captions question-only; do
  in_env ro "python scripts/check_qa_processor.py --input $OUT/$N-qa.jsonl --model-path $MODEL --report $OUT/$N-processor.json --limit 10"
done
```

Stop if this fails, or if `within_configured_context` is false for any question.

### 5. Answers (GPU, resumable)

Try `--limit 1` first.

```bash
for N in U-captions V_local-captions question-only; do
  sbatch $GPU --time=02:00:00 hpc/slurm/stage.sbatch python scripts/run_qa_vlm.py --model "$MODEL" \
    --input "$OUT/$N-qa.jsonl" --output "$OUT/$N-answers.jsonl" --max-new-tokens 16
done
```

### 6. Stop point

On the pilot, run step 7 with `--split pilot` and check that answers parse and captions
look sensible. Ten questions say nothing about which method is better.

Before held-out inference, confirm the defaults with the team, set the two configs'
status to frozen and commit. Then set `SPLIT=heldout`, use a new `OUT`, and repeat
steps 0-5 from that commit.

### 7. Score (CPU; the only step that reads answers)

```bash
for N in U-captions V_local-captions question-only; do
  in_env ro "python scripts/evaluate_egoschema_qa.py --input $OUT/$N-answers.jsonl --answers $ANSWERS --split $SPLIT --output $OUT/$N.evaluation.json"
done
```

Exit status 1 with `complete: false` means some questions have no valid answer. That is
expected if a video has no captions; check the input report before continuing.

### 8. Compare (held-out only, CPU)

```bash
in_env ro "python scripts/export_qa_paired_metrics.py --dataset egoschema --report U $PUBLISHED_U --report U-captions $OUT/U-captions.evaluation.json --report V_local-captions $OUT/V_local-captions.evaluation.json --report question-only $OUT/question-only.evaluation.json --bind U-captions $OUT/U-captions-qa.jsonl.report.json $OUT/U-captions-answers.jsonl --bind V_local-captions $OUT/V_local-captions-qa.jsonl.report.json $OUT/V_local-captions-answers.jsonl --bind question-only $OUT/question-only-qa.jsonl.report.json $OUT/question-only-answers.jsonl --output $OUT/paired.jsonl"
in_env ro "python scripts/analyze_family.py --input $OUT/paired.jsonl --family configs/egoschema_caption_qa_comparisons.json --unit cluster --output $OUT/comparisons.json"
in_env ro "python scripts/report_caption_qa.py --condition U-captions $OUT/U-captions.evaluation.json $OUT/U-captions-qa.jsonl.report.json $OUT/U-captions-answers.jsonl --condition V_local-captions $OUT/V_local-captions.evaluation.json $OUT/V_local-captions-qa.jsonl.report.json $OUT/V_local-captions-answers.jsonl --condition question-only $OUT/question-only.evaluation.json $OUT/question-only-qa.jsonl.report.json $OUT/question-only-answers.jsonl --output $OUT/summary"
```

Results: `comparisons.json` (differences, intervals, Holm p) and `summary.md`
(accuracy with caption counts).

### Things that trip people up

- Every script refuses to overwrite its output. Use a new `OUT` after changing anything.
- `run_ad_vlm.py` and `run_qa_vlm.py` fingerprint every `.py` and `.json` file in `src/`,
  `scripts/` and `configs/`. Do not edit code or configs, or switch commits, until all
  jobs of a split finish; resume will refuse otherwise. Record run hashes after that.
- `hpc/submit.sh qwen` uses Qwen3-VL-8B, not the pinned model. Use the commands above.

### Cost

Captions: roughly 3.2 GPU-hours per selector on the held-out set (490 x 15 moments at
the recorded 1.56 s per REFRAMED caption), so about 6.5 for U and V_local. This is an
estimate, not a measurement. Answers add a little more.

### Video-MME (optional, descriptive)

Use the `-none` frame inputs only, `--word-budget vad --cache-dir <media cache>` in step
1, 224 px in steps 2 and 3, `--max-side 224` in step 4, and
`scripts/evaluate_video_mme_qa.py` in step 7. There is no comparison family for it yet.
