# `src/` Overview

`src/` contains the core library for **PYRO-KD** (cue-driven keyframe/moment selection for long-video audio description (AD) and video question answering (QA)). The codebase is organized into modular packages corresponding to each stage of the pipeline:

1. **Data loading & validation** (`datasets/`) — Unified adapters, dataset loaders, split definitions, and §6 pre-commitment checks for MTG-AD, REFRAMED, EgoSchema, and canonical datasets (e.g., Video-MME).
2. **Low-level media, caching & feature utilities** (`utils/`) — FFmpeg-based media extraction, Silero VAD gap detection, Whisper/event/visual feature caching, cache validation, and standalone/exploratory selectors (`U`, `O`, `A`, `V`).
3. **Three-stream audio stack** (`audio/`) — VAD-gated Whisper ASR, AudioSet/CLAP tagging, non-speech event salience (NSE), speech cues (SC), and compact audio timelines.
4. **Moment selection** (`selection/`) — Unified selector registry and cue-bundle interface supporting uniform (`U`), visual (`V`, `V_mem`), audio (`A`, `A_cue`), fused audio+video (`AV` two-stage), oracle (`O`), and long-video hierarchical selection.
5. **MLLM generation** (`generation/`) — Prompt builders (P0/P1 AD and label-free QA), provenance and exemplar checks, resumable JSONL output/recovery, and model backends (`hf_vlm`, `qwen_omni`, `openai`, `gemini`, `echo`).
6. **Evaluation & statistics** (`evaluation/`) — Temporal P/R/F1 matching, semantic metrics (BERTScore, sentence cosine, OpenCLIP text cosine), rendered TTS speech-overlap diagnostics, LLM-judge rubrics, QA scoring, and paired bootstrap/significance tests.
7. **Experiment orchestration** (`experiments/`) — TOML config loading, `5 × 2 × 2` core matrix and ablation definitions, dev-only weight tuning, stage runners, and CSV/Markdown/SVG reporting.
8. **Placeholder packages** (`networks/`, top-level `main.py`) — Empty package/entrypoint stubs.

---

## Top-level files

| File | Role |
| --- | --- |
| [`__init__.py`](__init__.py) | Package marker for `src` (empty). |
| [`main.py`](main.py) | Empty top-level entrypoint stub. |

---

## `src/audio/`

Implements the **three-stream audio stack** (proposal §2–§3): VAD-gated speech transcription, non-speech audio-event tagging, and derived salience/speech-cue tracks plus compact prompt timelines.

| File | Role |
| --- | --- |
| [`__init__.py`](audio/__init__.py) | Package docstring describing the three-stream audio stack. |
| [`asr.py`](audio/asr.py) | VAD-gated Whisper ASR with word-level timestamps (`faster_whisper_transcriber`, `transcribe_regions`, `validate_segments`, `whisper_tag_events`). |
| [`cues_io.py`](audio/cues_io.py) | Computes, validates, hashes, and caches `audio_cues.json` (`CueBackends`, `compute_audio_cues`, `load_current_cues`, `load_cues_for_selection`). |
| [`salience.py`](audio/salience.py) | Computes non-speech event salience (NSE, proposal §3.1) from cached tracks: class onsets, embedding changes, loudness jumps, and spectral onset strength (`AudioEvent`, `events_to_track`, `normalize`). |
| [`speech_cues.py`](audio/speech_cues.py) | Extracts speech cues (SC, proposal §3.2): deictic phrases, semantic shift, speaker changes, and long silences (`SpeechCue`, `deictic_cues`, `semantic_shift_cues`, `speaker_change_cues`, `long_silence_cues`). |
| [`tagging.py`](audio/tagging.py) | Sliding-window AudioSet tagging (AST) and CLAP audio embeddings (proposal §2 third stream; `ast_model`, `clap_model`, `run_windowed`). |
| [`taxonomy.py`](audio/taxonomy.py) | Hand-set AudioSet superclasses and NSE label filtering for per-class trigger/suppress weights (`superclass_of`, `is_nse_label`). |
| [`timeline.py`](audio/timeline.py) | Formats cached speech/event cues into a compact clock-stamped text timeline for prompts (proposal §5.4; `timeline_items`, `format_timeline`). |

---

## `src/datasets/`

Provides benchmark loaders, a unified adapter interface, frozen split/membership helpers, and proposal §6 pre-commitment checks.

| File | Role |
| --- | --- |
| [`__init__.py`](datasets/__init__.py) | Package marker (empty). |
| [`adapters.py`](datasets/adapters.py) | Unified dataset interface (`VideoRecord`, `ADEvent`, `QAItem`, `ValidationReport`) and adapters (`MTGADAdapter`, `ReframedAdapter`, `EgoSchemaAdapter`, `CanonicalAdapter`, `build_adapter`) plus canonical JSONL row validation. |
| [`egoschema.py`](datasets/egoschema.py) | EgoSchema zero-shot QA annotation downloader, parser, and pilot/heldout splitter (`EgoSchemaItem`, `load_items`, `split_pilot`). |
| [`frozen_membership.py`](datasets/frozen_membership.py) | Extracts explicit frozen video/question IDs for cache preparation without inspecting labels (`unique_ids`, `frozen_video_ids`, `egoschema_ids`). |
| [`mtg_ad.py`](datasets/mtg_ad.py) | Mind the Gap (MTG-AD) inline-AD dataset loader, annotation/video downloader, and fixed dev/stratified split selectors (`MTGVideo`, `load_split`, `select_dev`, `select_stratified`). |
| [`precommit.py`](datasets/precommit.py) | Proposal §6 pre-commitment checks that record evidence for EgoSchema audio presence, Cue2Narrate access, long-form QA availability, and detector sanity. |
| [`reframed.py`](datasets/reframed.py) | REFRAMED movie-AD dataset metadata downloader, test-set decryptor, SRT cue merger (`merge_cues`), and pilot/test split loaders (`ReframedClip`, `load_split`). |
| [`srt.py`](datasets/srt.py) | Minimal `.srt` subtitle/AD parser (`SubtitleItem`, `srt_time_to_seconds`, `parse_srt`) used by REFRAMED. |

---

## `src/evaluation/`

Implements all AD and QA evaluation metrics, diagnostics, LLM-judge rubrics, and paired statistical tests (see also [`evaluation/README.md`](evaluation/README.md)).

| File | Role |
| --- | --- |
| [`README.md`](evaluation/README.md) | Detailed documentation of evaluation components, CLI usage, rubrics, rendered overlap, EgoSchema/Video-MME/REFRAMED protocols, and paired exports. |
| [`__init__.py`](evaluation/__init__.py) | Package docstring. |
| [`audio_diagnostics.py`](evaluation/audio_diagnostics.py) | Audio-cue diagnostics (proposal §7B): hand-label loading, detector P/R, trigger/suppress analysis, and silent GT visual coverage. |
| [`bertscore.py`](evaluation/bertscore.py) | Computes token-level BERTScore on temporally matched generated vs. reference AD pairs (`GeneratedADItem`, `compute_bertscore`). |
| [`clip_text.py`](evaluation/clip_text.py) | OpenCLIP text-text cosine similarity between generated and reference AD (proposal §7C; `openclip_text_encoder`, `pair_similarities`). |
| [`cosine_similarity.py`](evaluation/cosine_similarity.py) | Sentence-embedding cosine similarity for temporally matched AD pairs (`SentenceEncoder`, `compute_cosine_similarity`). |
| [`event_alignment.py`](evaluation/event_alignment.py) | Descriptive association between detected audio-event windows and AD start times (`alignment`). |
| [`event_detection.py`](evaluation/event_detection.py) | Window-level audio tagger precision/recall against explicitly reviewed human intervals (`score_event_windows`). |
| [`judge_rubric.py`](evaluation/judge_rubric.py) | Proposal Revision 1.5 five-criterion text-only LLM judge (`objectivity`, `concision_gap_fit`, `non_redundancy`, `specificity`, `grounding`; `judge_description`). |
| [`metrics.py`](evaluation/metrics.py) | Exact one-to-one temporal matching of selected/generated timestamps against ground truth (`TemporalMatch`, `match_timestamps`, `temporal_precision_recall_f1`, `temporal_tolerance_sweep`). |
| [`parsing.py`](evaluation/parsing.py) | Parses professional MTG-AD start times without inventing end times (`ADItem`, `parse_mtg_ad`). |
| [`placement.py`](evaluation/placement.py) | Placement diagnostics beyond temporal P/R/F1 (proposal §7A): estimated speech overlap, silence utilization, densest-window share, GT-in-gap fraction, and timeline SVG rendering. |
| [`qa.py`](evaluation/qa.py) | Multiple-choice QA scoring (proposal §7D): strict choice parsing, overall/by-length accuracy, and paired condition comparisons (`score_qa`, `paired_condition_comparison`). |
| [`rubric.py`](evaluation/rubric.py) | Provider-neutral, text-only four-criterion adaptation of MTG-AD's VideoA11y rubric (`Descriptive`, `Objective`, `Accurate`, `Clear`; `evaluate_rubric`). |
| [`significance.py`](evaluation/significance.py) | Standard-library hypothesis tests and multiplicity adjustment: Wilcoxon signed-rank, Holm correction, and exact McNemar (`wilcoxon_signed_rank`, `holm`, `mcnemar_exact`). |
| [`speech_overlap.py`](evaluation/speech_overlap.py) | Measures actual collision and silence-fit metrics on rendered TTS audio intervals accelerated via FFmpeg `atempo` (`evaluate_intervals`, `accelerate_rendered_audio`). |
| [`stats.py`](evaluation/stats.py) | Standard-library paired bootstrap confidence intervals over videos/clusters and Holm adjustment (`bootstrap_mean_ci`, `paired_bootstrap_diff`, `holm_adjust`). |

---

## `src/experiments/`

Drives config-based end-to-end experiments: the `5 × 2 × 2` core matrix, the 8 ablations, dev weight tuning, resumable execution, and final report generation.

| File | Role |
| --- | --- |
| [`__init__.py`](experiments/__init__.py) | Package docstring. |
| [`config.py`](experiments/config.py) | Loads, environment-expands, deep-merges, overrides, validates, and hashes TOML experiment configs (`load_config`, `stable_hash`, `ConfigError`). |
| [`data.py`](experiments/data.py) | Loads dataset records, computes per-video budgets `K`, and loads/caches validated `SelectionContext` inputs (`load_records`, `load_context`, `k_for`). |
| [`generation_stage.py`](experiments/generation_stage.py) | Implements `moments`, `generate`, `ablation5`, `evaluate-generation`, and `qa` experiment stages, including exemplar leakage checks and budget compliance. |
| [`io.py`](experiments/io.py) | Manages experiment output directory layout, atomic JSON writes, resumable JSONL append/deduplication, and `status.json` updates. |
| [`matrix.py`](experiments/matrix.py) | Enumerates the `5 × 2 × 2` core matrix and 8 ablations (proposal §5.2–§5.3) as `SelectionRun` and `GenerationRun` lists (`core_selections`, `core_generation_runs`, `ablation_selections`, `ablation5_runs`). |
| [`report.py`](experiments/report.py) | Aggregates `eval/*.json` into CSV/Markdown summary tables and dependency-free SVG bar charts (`make_report`, `selection_tables`, `generation_table`). |
| [`selection_stage.py`](experiments/selection_stage.py) | Runs `selector-only` selection, temporal/placement evaluation, and timeline SVG export without importing or calling any MLLM. |
| [`tuning.py`](experiments/tuning.py) | Dev-only grid-search weight tuning for the two-stage selector (proposal §5.1, Risk 6; `grid_points`, `tune`). |

---

## `src/generation/`

Handles AD and QA prompt construction, P1 professional exemplars, provenance and audio-timeline validation, resumable JSONL output/recovery, and MLLM inference backends.

| File | Role |
| --- | --- |
| [`__init__.py`](generation/__init__.py) | Package marker (empty). |
| [`audio_timeline.py`](generation/audio_timeline.py) | Builds and hashes compact estimated speech/event context shared by caption prompts and checks audio resume provenance (`render_timeline`, `contextual_timeline`, `check_audio_resume`). |
| [`backends.py`](generation/backends.py) | Unified `Backend` interface (`GenRequest`, `GenResult`, `build_backend`) wrapping `OpenAIBackend`, `GeminiBackend`, `HFVLMBackend`, `QwenOmniBackend`, and `EchoBackend`, with a pre-dispatch `SpendLedger` cap. |
| [`budget_repair.py`](generation/budget_repair.py) | Performs at most one optional model repair when a generated AD exceeds the gap word budget, preserving both drafts without truncating (`repair_once`). |
| [`exemplars.py`](generation/exemplars.py) | Loads provenance-checked, training-only professional AD prompt exemplars and validates resume priors (`load_exemplars`, `check_resume_prior`). |
| [`hf_vlm.py`](generation/hf_vlm.py) | Runs frozen open VLMs (e.g., Qwen2.5-VL / Qwen3-VL) via Hugging Face `transformers` (`resolve_model`, `load_model`, `build_conversation`, `generate_batch`). |
| [`jsonl_recovery.py`](generation/jsonl_recovery.py) | Losslessly inspects and repairs interrupted single-writer prediction JSONL tails before resuming, backing up the original bytes (`TailRecovery`, `apply_tail_recovery`). |
| [`native_audio.py`](generation/native_audio.py) | Loads explicit waveform spans centered on target moments for native-audio AD (ablation 5) without transcript substitution (`span_for_center`, `load_native_audio`). |
| [`omni.py`](generation/omni.py) | Qwen2.5 Omni text-output helper with optional waveform inputs (`load_model`, `encode`, `generate_one`). |
| [`outputs.py`](generation/outputs.py) | Reads, validates, deduplicates, and summarizes append-only generation JSONL files across requeued jobs (`read_rows`, `final_rows`, `status_counts`, `settled_ids`). |
| [`priors.py`](generation/priors.py) | Builds the P1 prior (AD guidelines + 3 sourced professional exemplars; proposal §5.2, RQ3; `prior_block`, `select_exemplars`). |
| [`prompts.py`](generation/prompts.py) | Constructs P0/P1 AD prompts, QA prompts, clock formatting, and gap word-limit calculations (`word_limit_for_gap`, `build_prompt`, `count_words`, `enforce_word_limit`). |
| [`provenance.py`](generation/provenance.py) | Captures runtime source, input JSONL, and frame digests and verifies resume fingerprints (`capture_provenance`, `check_resume_fingerprint`). |
| [`qa.py`](generation/qa.py) | Builds label-free multiple-choice QA prompts (`reject_labels`, `build_qa_prompt`) and strictly parses letter answers (`parse_answer`). |

---

## `src/networks/`

| File | Role |
| --- | --- |
| [`__init__.py`](networks/__init__.py) | Empty placeholder package for neural network modules. |

---

## `src/selection/`

Implements the **moment-selection algorithms** and provides a single registry interface over all selectors and ablation variants.

| File | Role |
| --- | --- |
| [`__init__.py`](selection/__init__.py) | Package docstring summarizing cue-driven moment selection (proposal §3, §5.1, §5.5). |
| [`cues.py`](selection/cues.py) | Aligns all visual, non-speech audio, and speech cue streams for one video onto a common time grid (`CueBundle`, `make_grid`, `build_cue_bundle`). |
| [`hierarchical.py`](selection/hierarchical.py) | Long-video hierarchical selection (proposal §5.5; ablation 7: flat vs. hierarchical): segments video, estimates capacity, allocates budget, and selects moments (`select_hierarchical`). |
| [`registry.py`](selection/registry.py) | Unified selector dispatch (`SelectionContext`, `Selection`, `run_selector`, `resolve_spec`, `spec_uses_visual`) across `U`, `V`, `V_mem`, `A`, `A_cue`, `AV`, `O`, and ablation specs. |
| [`two_stage.py`](selection/two_stage.py) | Proposal §5.1 two-stage selector (`AV`): generates VN/NSE/SC peak candidates, snaps them to feasible Silero VAD gaps, and greedily picks `K` moments with spacing, optional MMR, and running-memory novelty (`generate_candidates`, `greedy_select`, `select`). |

---

## `src/utils/`

Provides **media preprocessing, feature extraction/caching, cache validation, and baseline/helper selection modules** shared across the pipeline.

| File | Role |
| --- | --- |
| [`__init__.py`](utils/__init__.py) | Package marker (empty). |
| [`audio_features.py`](utils/audio_features.py) | Silero VAD speech/non-speech segmentation and per-gap acoustic feature extraction, hashing, and caching (`Gap`, `detect_speech`, `compute_audio_features`, `load_features`). |
| [`audio_selector.py`](utils/audio_selector.py) | Legacy/team audio-only selector (`A`): ranks non-speech VAD gaps by duration and acoustic features (`AudioCandidate`, `AudioSelector`). |
| [`cache_checks.py`](utils/cache_checks.py) | Validates cached manifests and audio feature files before downstream consumers use them (`media_cache_problem`, `malformed_audio_features`, `load_audio_features`). |
| [`event_checkpoints.py`](utils/event_checkpoints.py) | Atomic, content-checked batch checkpointing for single-writer CPU audio-event caching (`validate_batch`, `EventCheckpoints`). |
| [`event_features.py`](utils/event_features.py) | Builds deterministic audio-event time grids, centered windows, and non-speech cue tracks (`event_times`, `centered_window`, `event_cues`). |
| [`fused_candidates.py`](utils/fused_candidates.py) | Exploratory A/AV candidate generator with inspectable, independently weighted cues (`event_score`, `make_candidates`). |
| [`gap_snapping.py`](utils/gap_snapping.py) | Separates event salience from feasible AD placement by snapping salient moments to VAD gaps (`SnappedMoment`, `snap_to_gap`). |
| [`hierarchical_budget.py`](utils/hierarchical_budget.py) | Explicit video segmentation and capacity-aware fixed-budget allocation for long videos (`segment_video`, `BudgetAllocation`, `allocate_budget`). |
| [`media.py`](utils/media.py) | Timestamp-preserving FFmpeg/ffprobe media extraction (16 kHz WAV and 2 fps frames), manifest hashing, and cache completeness checks (`MediaInfo`, `preprocess_video`, `load_audio`, `load_frames`). |
| [`onset_features.py`](utils/onset_features.py) | Computes a lightweight full-audio spectral-flux onset cue on a 1-second grid (`bin_onsets`, `compute_onsets`). |
| [`placed_selection.py`](utils/placed_selection.py) | Ranks feasible placements with running memory updated only by selected candidates (`Candidate`, `Selected`, `select_placed`). |
| [`selection.py`](utils/selection.py) | Shared budget calculation (`k_for_duration`), uniform (`U`) and oracle (`O`) timestamp selectors, and `select_top_k`. |
| [`speech_cues.py`](utils/speech_cues.py) | Derives auditable ASR-based speech cue tracks without AD references or visual inputs (`speech_chunks`, `cue_tracks`). |
| [`speech_features.py`](utils/speech_features.py) | Runs Whisper transcription restricted to VAD-positive speech windows with absolute word timestamps (`speech_windows`, `transcribe_gated`). |
| [`visual_features.py`](utils/visual_features.py) | Computes, validates, and caches shot boundaries (PySceneDetect) and OpenCLIP frame embeddings/novelty curves (`novelty_curve`, `detect_shots`, `compute_visual_features`, `load_validated_features`). |
| [`visual_selector.py`](utils/visual_selector.py) | Legacy/team visual selector (`VisualSelector`) using OpenCLIP frame embeddings to compute frame-to-frame visual novelty. |
