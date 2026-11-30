# Evaluation components

Report the components separately; there is no combined project-wide score.

| Component | Question / meaning | Implementation |
| --- | --- | --- |
| Temporal Precision/Recall/F1 | Did we choose the right moment? One-to-one matching of professional AD start times, primarily at +/-2 seconds. | `metrics.py` |
| BERTScore | Token-level semantic correspondence between temporally matched generated and professional AD. | `bertscore.py` |
| Sentence cosine | Sentence-level semantic correspondence for the same matched pairs. | `cosine_similarity.py` |
| Proposal rubric | LLM-judge ratings on the five Proposal Revision 1.5 criteria, each 1-5. Not yet calibrated or run. | `judge_rubric.py` |
| MTG-AD rubric variant | Text-only ratings on four MTG-AD / VideoA11y dimensions, each 1-5. | `rubric.py` |

Dialogue redundancy (MTG-style **does-not-restate**) and **TTS overlap / gap fit**
must be reported as separate metrics. The four-criterion rubric does not cover
them. The five-criterion rubric asks a judge about concision/gap fit and
non-redundancy, but those text-only ratings do not replace measured values.

## Evaluate a generation run

```bash
uv run --no-sync python scripts/evaluate_ad.py \
  --input outputs/qwen3-vl-8b/mtg-ad_U_dev_P0.jsonl \
  --data-dir data/mtg-ad --split validation \
  --output outputs/qwen3-vl-8b/mtg-ad_U_dev_P0.evaluation.json
```

Use `--split test` for test annotations. `--tolerance` defaults to `2.0`
seconds (inclusive). `--lang` and `--bert-model` configure BERTScore;
`--cosine-model` defaults to `sentence-transformers/all-mpnet-base-v2`.
The script does not download datasets, run selectors/generation, or call rubric
providers. Real semantic scoring requires the declared model dependencies and
may download model weights on first use.

The callable `scripts.evaluate_ad.evaluate_ad(generated_path, data_dir, split,
...)` returns the same JSON-compatible report. Tests and library callers may
inject `bert_scorer` and `encoder` to avoid model loading. Annotations are loaded
through `mtg_ad.load_split`; its existing `MTGVideo.ad` items are used directly.
Each video is matched once. Both semantic functions receive the identical
`TemporalMatch` list/objects; only those pairs enter the semantic scorers.
The default BERTScore model and sentence encoder are loaded lazily on the first
matched pair and reused across every video in the run.

The report contains `videos`, `aggregate`, input/model metadata, scope/coverage,
and generation/semantic errors. Generated-item order and row metadata are
retained so each match index identifies its source entry. Successful rows need
a nonblank string `video_id`, finite nonnegative numeric `time`, and nonblank
string `output`. Rows containing an `error` key still need `video_id`/`time`;
they are counted/reported but excluded from predictions and semantic scoring.
An error followed by a successful retry is allowed and its error attempt is
still reported. Repeated successful IDs are rejected to avoid double counting.
Blank JSONL lines are ignored; malformed rows fail with a file/line diagnostic.

By default, evaluate only IDs represented in the input, including error-only
videos. This supports dev subsets of the larger validation split. Other split
IDs are listed in `coverage.split_video_ids_without_input`; use `--all-videos`
to include them as empty predictions (their GT entries become false negatives).
Unknown input video IDs are rejected before scoring. One experiment is expected
per file: conflicting selector/model/model_id/prior/quant values are rejected
instead of pooling different runs.

Dataset temporal TP/FP/FN are sums over evaluated videos; Precision/Recall/F1
are micro scores calculated from those totals. `total_matched_pairs` is summed
TP, and mean temporal error pools all matches. BERTScore P/R/F1 means and cosine
mean/median pool scored matched pairs, rather than averaging per-video means.
Unavailable scores remain `null`; genuine zero scores remain zero. Each metric
reports its scored-pair count, which can be below total matches if model calls
fail. Both-empty temporal inputs have undefined (`null`) P/R/F1, as in the
existing metrics; empty predictions with nonempty GT have zero P/R/F1.

Semantic failures are recorded per video/metric while preserving temporal and
other successful metric results. The CLI saves the report and returns status 1
if any generation-error rows or semantic failures exist; invalid inputs return
status 2. A completely empty input is labeled `empty_input`. Failed generations
are excluded by design, so these temporal counts describe successfully generated
AD; isolated selector evaluation still needs the complete selector output.
There is no mAP, combined project score, or rubric networking in this script.

## Proposal rubric (five criteria)

Proposal Revision 1.5 (section 7C) specifies this rubric, so report it as the
project's rubric. The definitions are stored in
`judge_rubric.PROPOSAL_CRITERIA`, version `proposal-5criteria-v1`:

- **objectivity:** Describes what is visible without opinion, interpretation, or guesses about intent or emotion.
- **concision_gap_fit:** Says the important thing in few words and fits the given word budget for this silence.
- **non_redundancy:** Does not repeat what the dialogue or the audio (music, sounds) already conveys to a listener.
- **specificity:** Names concrete people, objects, actions, and settings instead of vague terms.
- **grounding:** Consistent with the reference description and context; invents no entities or events.

Call `judge_rubric.judge_description(description, judge, word_limit=...,
reference=..., transcript=..., audio_timeline=...)`, where the caller supplies
`judge(prompt: str) -> str`. The reply must hold one JSON object with every
criterion in [1, 5] and a nonempty rationale; other replies and judge errors
raise `JudgeError`. The judge sees text only, and results carry
`visual_accuracy_verified: false`.

Status: no judge model or settings have been chosen, no calibration sample has
been rated, and no script in `scripts/` runs this rubric. There are no project
ratings. A paid judge needs an approved spending cap.

## MTG-AD four-criterion variant

This is a separate text-only adaptation. Do not pool or compare its ratings with
the five-criterion rubric. This section, "Calling the four-criterion rubric" and
"Modes and evidence limits" describe `rubric.py` only. These definitions preserve
the terminology and intent of Google's
[MTG-AD VideoA11y-Ref evaluator](https://github.com/google/mtg-ad/blob/98854450bee6241f3e1c17eb819a9d5f6ad4ff12/evaluation/metrics.py#L378)
and [Quality-RF evaluator](https://github.com/google/mtg-ad/blob/98854450bee6241f3e1c17eb819a9d5f6ad4ff12/evaluation/reference_free.py).
The definitions are also stored in `rubric.RUBRIC_DEFINITIONS`:

- **Descriptive:** Whether the AD provides useful and sufficiently specific visual information about important people, objects, actions, settings, and relevant properties.
- **Objective:** Whether the AD reports observable visual information without speculation, unsupported interpretation, opinions, or invented relationships/attributes.
- **Accurate:** Whether described entities, actions, properties, spatial relations, and other visual facts are correct and grounded.
- **Clear:** Whether the AD is understandable, coherent, uses unambiguous references, and is easy for a blind or low-vision listener to follow.

## Calling the four-criterion rubric

```python
from src.evaluation.rubric import evaluate_rubric

# my_judge is supplied by the caller: judge(prompt: str) -> str.
result = evaluate_rubric(
    "A woman waves at the camera.",
    ground_truth_description="A woman waves.",
    transcript=None,
    judge=my_judge,
)
```

The injected judge receives a versioned prompt and returns text containing a
single JSON object, for example:

```json
{"descriptive": 4, "objective": 5, "accurate": 4, "clear": 5, "rationale": "Explain the evidence and its limits."}
```

Raw JSON, markdown-fenced JSON, and prose surrounding one JSON object are
accepted. Title-case field names and MTG-AD's `Reason` alias are normalized.
Each score must be a finite JSON number in [1, 5]; fractional values are
allowed. Numeric strings, booleans, missing scores, duplicate keys, multiple
objects, and malformed JSON are rejected. A nonempty rationale is required.
Judge exceptions, explicit error responses, and invalid output raise
`RubricEvaluationError`; they never become zero ratings. `mean_score` is
calculated locally as convenience metadata over the four ratings only.

## Modes and evidence limits

- **Reference-based:** Supplying nonblank professional GT AD selects
  `reference_based`. Ratings follow VideoA11y-Ref's comparison with the
  professional description. The reference may be incomplete, and agreement
  with it does not independently verify every visual fact.
- **Reference-free / transcript-aware:** Omitting GT (or supplying blank GT)
  selects `reference_free`. A transcript is optional; it supplies spoken
  context. Transcript alone cannot establish visual factual accuracy. All
  four ratings are provisional text-only judgments, particularly Accurate.
  The judge should return an error if it cannot justify provisional ratings,
  rather than guessing or treating missing evidence as a correct/incorrect fact.

Unlike MTG-AD's video-grounded Quality-RF evaluator, this module does not pass
video to the judge. Both modes return `accuracy_verified: false` and an
explicit `limitations` field. These modes should not be pooled or labeled as
video-grounded accuracy measurements.

The response includes `mode` and `rubric_version`. The prompt is deterministic
for fixed inputs, but judge responses need not be. For reproducible experiments,
the caller should record inputs, prompt/version, judge model/version, generation
settings, and raw responses, and cache/reuse responses as appropriate. Provider
adapters, API calls, caching, and the final CLI are outside this module.

## Offline tests

```bash
uv run --offline --no-sync python -m unittest discover -s tests -v
```

All normal tests use injected/mock judges and encoders, with no network calls
or pretrained-model downloads. `--no-sync` permits these standard-library tests
to run in the existing macOS environment despite the project's CUDA PyTorch
wheel incompatibility; it does not validate real model/provider integration.

## Rendered speech overlap (Revision 1.5)

`scripts/evaluate_rendered_overlap.py` measures actual TTS audio after ffmpeg
`atempo=1.2`, using the resulting 16 kHz PCM sample count. It does not estimate
speech duration from a word cap or remove leading/trailing silence. Provide JSONL
with `id`, `video_id`, `time` (playback placement), `output` (generated text),
`tts_audio` (unaccelerated waveform path), `tts_playback_speed: 1.0`,
`tts_audio_sha256`, and `tts_text_sha256` (SHA256 of the exact UTF-8 output text).
The TTS producer must bind the audio to that text; hashes verify artifact
consistency, not spoken semantic content. No TTS provider is invoked here.

```bash
python scripts/evaluate_rendered_overlap.py --input rendered_predictions.jsonl \
  --cache-dir /scratch/yy5919/pyro-kd-derived/cache/reframed \
  --output-dir NEW_OVERLAP_DIRECTORY
```

The output directory must be new. It retains accelerated WAVs and `report.json`;
a failed run leaves artifacts without a complete report, never a partial success.
Current media/VAD caches and Whisper waveform/gate provenance are checked first.
Per-description and per-video results report VAD collision, Whisper word collision,
and their union separately. Per-description summed collisions and unique timeline
collisions differ when narrations overlap. `narration_excess_layer_seconds` measures
extra narration layers (three simultaneous narrations count two extra layers), not
just the duration with at least two narrations. Out-of-video playback is explicitly
reported and cannot count as successful silence usage. Zero-length Whisper words
contribute no duration. Empty evaluation has undefined fit fraction.

This evaluates only the supplied successful rendered predictions. Generation
failures, selector shortfalls and missing videos need separate coverage reporting.
It is not a selector OP score: candidate narration is not yet available during
selection. GF/OP selection mechanics and their development calibration remain
outstanding. Measured results for the rendered core runs are the `tts_*` fields in
`docs/results/reframed-formal-core/` and the tables in
`docs/results/reframed-formal-gap-utilization/`.

The experiment runner's generation report also carries an `overlap_seconds`
estimate from word counts and VAD speech, not from rendered audio. It is `null`
for a video without speech intervals or without any valid description, and such
videos are left out of its mean.

## EgoSchema QA accuracy

Use `scripts/evaluate_egoschema_qa.py --input PREDICTIONS.jsonl --answers
/scratch/yy5919/pyro-kd-derived/datasets/egoschema/subset_answers.json --split
pilot --output NEW_SCORE.json` (or `--split heldout`). The frozen config defines
10 pilot and490 held-out IDs and the label-file SHA. The generation input builder
and QA runner never load these labels. Evaluation refuses absent/empty predictions,
changed label membership, pilot/held-out contamination, mixed run fingerprints or
selectors, duplicate successes, and an index inconsistent with the strict letter
parser. Malformed JSON lines fail explicitly; interrupted files require recovery.

Primary accuracy uses every ID in the declared partition as the denominator.
Missing, invalid, truncated and failed predictions count incorrect. Valid-only
accuracy is a separate diagnostic and never replaces the primary figure. Error
attempts superseded by a successful retry are counted separately; they do not add
questions. Per-question outcomes retain IDs for later paired analysis. Incomplete
coverage/invalid outputs are saved with `complete=false` and exit status1.

This implementation has been tested with synthetic unit fixtures only. No actual
EgoSchema predictions or accuracy results exist yet; GPU smoke remains required.

Prediction-tail recovery: the AD and QA runners now inspect output JSONL before
resuming. An unterminated malformed final line (including a partial UTF-8 code
point) is removed only after preserving the exact original file as
`<output>.before-recovery-<SHA256>.bin`. A valid final object without a newline is
retained and delimited. Publication uses atomic replacement; changes detected
since inspection abort repair. Complete/interior corruption is never silently
skipped. Existing prediction fingerprints are checked first; a partial-only file
needs its matching provenance sidecar. Dry runs inspect but do not repair files.
This assumes the job registry's single-writer rule; do not run two writers for
one output. The strict evaluator can then consume resumed files without silently
discarding malformed records. No real prediction file has required recovery yet.

Video-MME long QA: `scripts/evaluate_video_mme_qa.py` uses
`configs/video_mme_long_questions.json` as the fixed question denominator and
links it to the pinned video subset and annotation-file hash. It refuses empty
predictions before accessing labels, then reads only the selected question IDs,
video IDs and answers. Prediction inputs must use dataset `video-mme`, split
`long-heldout`, and source_sha256 keys `question_membership` and `subset` matching
those configuration files. The shared QA runner preserves these fields.
Missing/invalid/truncated/failed answers count incorrect; per-video and per-domain
accuracy uses the same denominator policy. Mixed conditions and source mismatches
fail explicitly. Run with `--input <actual-predictions.jsonl> --annotations
<pinned-parquet> --output <new-score.json>` in the data environment. No real
predictions or scores exist yet. This is selected-subset accuracy, not a claim
about the whole Video-MME benchmark. Duration-stratified analysis and final
selection/inference protocol are still pending.

For paired QA comparisons, export evaluated outcomes with
`scripts/export_qa_paired_metrics.py --dataset video-mme --report U <u-score.json>
--report V <v-score.json> --output <new-paired.jsonl>` (use `egoschema` for that
benchmark). The exporter requires identical frozen provenance, question IDs,
video mappings and answer indices across conditions, validates per-row outcomes
against aggregate accuracy, and retains missing/failed/invalid answers as zero.
It records source report hashes in an adjacent provenance JSON.

Pass the export to `analyze_paired.py` or `analyze_family.py` with `--unit cluster`
and metric `accuracy`. The cluster is the video, so multiple Video-MME questions
are resampled together. The estimand is equal-video mean accuracy difference;
with three questions per selected Video-MME video it also equals the overall
question-accuracy difference. EgoSchema has one question per video. Predeclare
comparison families before scoring; use the existing Holm correction for the
family, retaining unavailable comparisons rather than shrinking it. No actual
QA confidence intervals or superiority claims have been produced yet.


### REFRAMED generated descriptions

`scripts/evaluate_ad.py --dataset reframed` now adapts the official US AD track,
merging adjacent cues at <=0.5s before the same one-to-one temporal and matched
text metrics used for MTG-AD. Each clip retains its `movie_id`; aggregate temporal
counts are descriptive pooled counts, not movie-independent confidence intervals.
Use movie clusters in later paired statistics. The `cosine` metric here is sentence
embedding similarity, not the separately required OpenCLIP image/text score.

For the later development smoke, supply the frozen ten-clip membership and include
missing clips explicitly:

```bash
python scripts/evaluate_ad.py --dataset reframed --data-dir /scratch/yy5919/pyro-kd-derived/datasets/reframed --split validation --selection-config configs/reframed_splits.json --all-videos --input <actual-predictions.jsonl> --output <new-evaluation.json> --bert-model <frozen-local-model> --cosine-model <frozen-local-model>
```

The selection file must match the official split; unknown prediction IDs fail.
Its SHA256 is retained in the CLI report. Mixed backend, audio context, selection
condition or generation fingerprints fail. Empty/error/missing predictions never
become successful descriptions. Semantic model failures remain explicit and
matched-only semantic means must be interpreted alongside temporal coverage.
Only synthetic injected-scorer tests have exercised this new dataset path; no
real REFRAMED generation metrics are available yet. Semantic model pins, OpenCLIP,
rendered overlap and calibrated judges remain separate required work.

### Paired REFRAMED temporal export

`export_ad_paired_metrics.py --report NAME FILE` (repeat for each condition)
accepts only complete frozen selected-video reports with recorded generation
fingerprints and selection hashes. Each report must come from `evaluate_ad.py
--dataset reframed --selection-config ... --all-videos`. The exporter checks
identical clip/movie membership, merged-reference hashes and temporal protocol,
and reconstructs precision/recall/F1 from TP/FP/FN. Missing generations remain zero
where a reference exists; truly empty reference/prediction pairs retain null.
Generation errors/counts remain in the exported rows.

```bash
python scripts/export_ad_paired_metrics.py --report A <A-evaluation.json> --report B <B-evaluation.json> --output <paired-temporal.jsonl>
python scripts/analyze_paired.py --input <paired-temporal.jsonl> --output <paired-analysis.json> --a A --b B --metric temporal_f1 --unit cluster
```

The estimand is an equal-movie mean of within-movie clip metrics, not pooled F1.
Use the predeclared comparison family with `analyze_family.py` for Holm-adjusted
inference. This export covers temporal metrics only: matched-only BERTScore and
sentence cosine need separate coverage-aware analysis, and OpenCLIP/human/judge
metrics remain separate. Synthetic tests verify clustering and comparability;
no real paired AD scores have been exported yet.
