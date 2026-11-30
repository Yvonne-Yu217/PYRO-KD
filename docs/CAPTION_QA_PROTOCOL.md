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
- **Unfinished captions** (missing, or a retryable error) stop the build.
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

## Running it

Run from the repository root on the cluster. Set `QA` (frozen frame-QA inputs), `OUT`
(a new output directory), `MODEL` (the pinned Qwen2.5-VL-7B snapshot) and `ANSWERS`
(the EgoSchema label file) first. Start with the **pilot** inputs and `--split pilot`.
Writing into a new directory avoids touching the published outputs.

```bash
# 1. Moments (CPU), for U and V_local
python scripts/build_caption_moments.py --frame-inputs "$QA/U.jsonl" --word-budget no-audio --output "$OUT/U-moments.jsonl"

# 2. Captions (GPU; resumable)
python scripts/run_ad_vlm.py --model "$MODEL" --input "$OUT/U-moments.jsonl" --output "$OUT/U-captions.jsonl" \
  --prior P0 --audio-context none --max-side 768 --max-new-tokens 128 --batch-size 1 --attn-impl sdpa

# 3. QA inputs (CPU)
python scripts/build_caption_qa_inputs.py --evidence captions --frame-inputs "$QA/U.jsonl" --moments "$OUT/U-moments.jsonl" \
  --captions "$OUT/U-captions.jsonl" --expected-model "$MODEL" --expected-max-side 768 --output "$OUT/U-caption-qa.jsonl"
python scripts/build_caption_qa_inputs.py --evidence none --frame-inputs "$QA/U.jsonl" --output "$OUT/question-only-qa.jsonl"

# 4. Text-only smoke check (CPU processor, no weights). Never run yet with zero images: do this first.
python scripts/check_qa_processor.py --input "$OUT/U-caption-qa.jsonl" --model-path "$MODEL" --report "$OUT/U-processor.json"

# 5. Answers (GPU; resumable). Try --limit 1 first.
python scripts/run_qa_vlm.py --model "$MODEL" --input "$OUT/U-caption-qa.jsonl" --output "$OUT/U-caption-answers.jsonl"

# 6. Score, after the family is frozen (the only step that reads answers)
python scripts/evaluate_egoschema_qa.py --input "$OUT/U-caption-answers.jsonl" --answers "$ANSWERS" --split heldout \
  --output "$OUT/U-captions.evaluation.json"

# 7. Compare (add --report U <published U evaluation> and the other conditions)
python scripts/export_qa_paired_metrics.py --dataset egoschema --report U-captions "$OUT/U-captions.evaluation.json" \
  --report question-only "$OUT/question-only.evaluation.json" --output "$OUT/paired.jsonl"
python scripts/analyze_family.py --input "$OUT/paired.jsonl" --family configs/egoschema_caption_qa_comparisons.json \
  --unit cluster --output "$OUT/comparisons.json"
python scripts/report_caption_qa.py --condition U-captions "$OUT/U-captions.evaluation.json" \
  "$OUT/U-caption-qa.jsonl.report.json" --output "$OUT/summary"
```

`run_ad_vlm.py` and `run_qa_vlm.py` fingerprint every file in `src/`, `scripts/` and
`configs/`. Finish one condition from one checkout: changing code in between makes
resume refuse. Record frozen hashes in a separate file or after all runs finish,
because editing a JSON config also changes the fingerprint.

## Before held-out inference

Confirm with the team: scope, caption length, drop or truncate, comparisons. Check the
prompt on the 10 pilot questions only. Then freeze the plan and the comparison family.
EgoSchema captions cost roughly 3.2 GPU-hours per selector (490 x 15 moments at the
recorded 1.56 s per caption, an estimate from REFRAMED).
