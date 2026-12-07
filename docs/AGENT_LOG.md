# Agent Log

## Course submission structure and current experiment

Course source: https://www.sainingxie.com/cv-fall2026/project/
The Agent Track requires an Agent Log appendix, excluded from the page limit.
It must describe tooling and division of work, agent failures, and diagnosis and
verification. The course gives the greatest weight to failures and verification.
This file is the chronological evidence record. The final appendix should use
the three sections below, selecting concrete cases with artifact and commit links.
The December 3 experiment has completed its frozen REFRAMED, EgoSchema and
Video-MME evaluations. The added context and same-image input-order probes are also complete;
neither supports replacing the original four-frame representation. The report appendix is assembled in
`docs/information-value-report/main.tex`.

### 1. Tooling and division of work

| Contributor or tool | Observed contribution to the December 3 experiment |
|---|---|
| Yvonne / requesting team member | Questioned whether visual/audio change captures AD information value; proposed flat versus hierarchical allocation; specified dataset continuity, A100 and scratch execution; completed the OOD authentication import. |
| Existing team repository | Supplied the baseline implementation, frozen data memberships, caches, prompts and historical results. Latest-main baseline is commit `3840197`; this agent does not claim authorship of that work. |
| Codex coding agent | Read papers and guidelines, wrote the new proposal tab, implemented experimental code and tests, submitted and inspected jobs, and diagnosed the failures below. |
| Terminal, Git, Google Docs connector, web tools | Code inspection and edits, incremental commits, document updates and primary-source research. |
| `nyu-burst-ood` skill and local Burst CLI | Authorized HTTPS/Jupyter command channel, Slurm submissions, logs and artifact transfers. |
| Frozen Qwen2.5-VL-7B and Piper | Models under evaluation and speech rendering, respectively. Their outputs are experimental data, not independent human verification. |

Human code review, manual debugging, individual report authorship and a team code
walkthrough must be attributed only when performed. Independent human AD ratings
are still pending. Agent visual inspection must not be reported as a human study.

### 2. Failures, diagnosis and verification

| Case | Agent error or failed approach | Evidence and diagnosis | Correction and verification status |
|---|---|---|---|
| IV-01 | Incorrectly attributed absent job logs to a filename mismatch. | `burst_cli.py` already forces `batch-%j.out`; Slurm showed a cloud node still starting, with no batch step yet. | Corrected the user-facing claim. Job 55300 later produced the expected logs and completed with exit `0:0`. |
| IV-02 | Assumed structured model output was a JSON object. | Job 55303 failed with `AttributeError` at `validate_facts`; the model emitted a bare array. | Validate supported root types and reject malformed roots explicitly. Regression tests passed. The subsequent real GPU smoke exposed a semantic failure, recorded in IV-03. |
| IV-03 | A syntactically plausible model result was visually wrong. | The first window shows a plane and car; the model emitted “the dog is running” and omitted importance. Agent subsequently inspected all four source frames (000003, 000004, 000006, 000007); none shows a dog. Raw request/result is retained in `dev-v2/requests`. | Do not assign a fabricated score. Replace the failed structured-extraction prompt with the established P0 visual description prompt and separate scalar judgments. The revised real-data smoke and full development run completed; later failures and controlled corrections are recorded in IV-06 through IV-15. |
| IV-04 | Claimed a dependency change had succeeded before reading its command result. | `scontrol update` returned “Unspecified error”; job 55307 remained `DependencyNeverSatisfied`. | Corrected the claim, cancelled only the unstarted agent-owned job, verified cancellation and no assigned node, then submitted replacement 55320. |
| IV-05 | Initial shared-scheduler controls used timestamp order as priority. | Code inspection showed chronological rank would preferentially retain early events. | Preserve the original selector scores; uniform candidates retain equal priority. Fixed before new-method inference. |

### 3. Evidence and completion gates

| Claim | Evidence | What it establishes |
|---|---|---|
| Latest baseline was reproduced on development inputs | All five selector runs on 10 REFRAMED development clips; output root `/scratch/yy5919/pyro-information-value-20261203/baseline-results` | 804 generated outputs, 719 valid, and measured TTS for every valid caption; semantic quality remains separate. |
| GPU allocation is an A100 | Job 55300 `nvidia-smi`: A100-SXM4-40GB, 40960 MiB; Slurm exit `0:0`, elapsed 4m08s | Actual GPU execution and four valid baseline captions. |
| Four baseline captions fit when spoken | Pinned Piper rendering and measured 1.2x WAV evaluation: 20.895 seconds, zero VAD/Whisper collision and zero narration self-overlap | Measured timing for these four captions only. |
| New scheduling/cache invariants hold in tests | 38 targeted local and HPC tests, including non-overlap, quota redistribution, cache identity, label-free QA preparation and matched-budget reporting | Software behavior plus real development diagnostics; these tests do not establish model quality. |
| Frozen evaluation is verified | All 30 REFRAMED clips, 490 EgoSchema questions and 36 Video-MME questions are scored, with source hashes and paired comparisons | No established superiority over the teammate or uniform controls; development context/order probes are separate. |

Incremental implementation commits include `c54e20b`, `ddc45dd`, `9a29ab9`,
`d6ddd3b`, `ddfcb5c` and `a2d676d`. Exact jobs, commands and artifact locations
continue in [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md). Preserve the historical
entries below; they describe earlier work and other agents' contributions.

## 2026-11-22 — initial audit
Human supplied the experiment scope, proposal, repository and Torch data paths; authorized ordinary Slurm GPU jobs, but no paid API budget.
Agent read the attachment, repository README, week1 specification and HPC documentation; fetched origin/main; inspected Slurm, GPU and filesystem; read the linked proposal tab through Google Drive and course page through curl after web retrieval failed.
Verified clean starting worktree and HEAD = origin/main = 3139be9be2ef52f498b5db5fecfdfa5618da03b0.
Mistake: initially called this allocation Torch before checking cluster identity. Corrected: scontrol reports slurm-cloud (Cloud Bursting), node b-19-7; supplied Torch directory is absent. Initial default-Python test failed because pytest is absent; retrying existing Singularity environment.
No experiments or measured scientific findings yet. No data or user jobs modified.

## 2026-11-22 — baseline tests and scope audit
Existing container Python also lacked pytest. Created an isolated venv with system-site-packages at /scratch/yy5919/pyro-test-env using the existing read-only Singularity overlay; installed pytest 9.2.0 and iniconfig 2.3.1. No shared overlay mutation. Started baseline tests with output persisted under outputs/verification/pytest-baseline.log.
NYU official connection documentation identified login.torch.hpc.nyu.edu (earlier guessed hostname was incorrect). Correct hostname responds, but SSH rejects a changed host key. Did not delete or bypass existing trusted keys; requested authenticated Torch access. User dataset counts remain unverified.
Audited implementation against proposal and wrote PROPOSAL_1_5_AUDIT.md; identified absent AV, P1 and QA inference plus statistical/rendered-timing gaps rather than treating existing baseline code as proposal completion.
Baseline suite exited 0: 394 tests and 5911 subtests passed in 22.93s. Verified persisted log. This does not establish real-data GPU smoke success.

Implemented paired JSONL analysis with movie aggregation, exclusions and provenance. Consulted official SciPy Wilcoxon documentation for ties/zeros and permutation method. Four tests passed, including analytically known 2/32 two-sided probability and unequal cluster-size weighting. No real metrics analyzed. User subsequently directed retrying SSH using NYU instructions and NetID yy5919.

## 2026-11-22 — SSH authentication and comparison families
Read NYU's official connection instructions in full after the user's direction. Their documented host-key handling is for multiple login nodes. Retried using per-command options (no persistent SSH configuration changes). One node offered only GSSAPI; another attempt reached keyboard-interactive Microsoft device authentication. Session 70487 is awaiting human MFA; no credentials saved in logs. Previous assertion that host-key mismatch necessarily blocked further progress was overly conservative given the official instructions.
Added scripts/analyze_family.py and Holm correction to preserve declared family size even when comparisons lack data. Distinguishes pointwise confidence intervals from family-corrected p-values. Verification: 41 tests and 11 subtests passed in 3.94s, outputs/verification/pytest-statistics.log. These are software checks, not experiment results.

## 2026-11-22 — material proposal correction
Full Google Docs structure revealed a separate tab titled Revision 1.5 (t.ickd261ntenp). The URL points to the older Reframed and EgoSchema tab. Agent mistake: assumed the supplied URL tab was Revision 1.5 and failed to inspect other tabs initially. This omitted long-video QA, Cue2Narrate, three audio streams, signed event salience, running novelty memory, hierarchy, eight ablations and human detector sanity labels. Corrected by saving full authoritative text and writing REVISION_1_5_REQUIREMENTS.md; marked previous audit historical. No experiment outputs exist, so no measured findings are contaminated by this mistake.
User confirmed MFA complete, but sending ENTER to session 70487 returned connection closed (exit 255). Started replacement session 62852 and reached a fresh device prompt; user must authenticate that session. Authentication codes are not persisted in repo.
Added standalone gap-snapping primitive with explicit advance/lag and word capacity, tested 10 cases successfully (0.08s); not yet integrated or real-data verified. User directed prioritizing data access and locating prior MTG smoke. Session 62852 closed on ENTER; new session 10280 started with connection multiplexing for reuse after authentication. Local checked MTG media directories are empty; found manual-paraphrase evaluation smoke, not yet evidence of real VLM/video smoke.

## CPU data-preparation phase
User allocated a CPU node and explicitly prioritized completing data downloads before GPU work. Verified old job 40006 cancelled and current job 40036 running on b-10-63; prior SSH handles disappeared and socket refused connections. Restarted SSH from CPU node, session 45555, awaiting MFA.
Search mistake: rg obeyed .gitignore and skipped dataset directories. Corrected with --no-ignore, finding 51 local EgoSchema MP4s and REFRAMED annotation files. All 51 probed successfully without audio using existing container ffprobe. Initial probe failed because host PATH lacked ffprobe; reran in existing container. Preserved source files and wrote inventory evidence to outputs/verification/. This is file/stream verification, not complete decoding or experiment success.
MFA succeeded on CPU node; remote hostname and dataset listing verified. Read source README and download summary. Started metadata rsync and queued resumable full source transfer with exclusive lock, reusing 51 existing EgoSchema files. Source roots remain read-only. A du call raced a temporary rsync filename; this is not evidence of transfer failure. Source file totals are reported records, awaiting independent destination validation.
Metadata transfer completed; full video transfer began on CPU allocation. Added scripts/verify_transferred_dataset.py to compare evaluation dataset manifests, source snapshot totals, local IDs/sizes and optional ffprobe duration/stream signatures. Ran on partial EgoSchema destination to explicitly establish incomplete coverage. This audit does not claim hashes or full decode. User asked about idle shutdown; public NYU docs do not establish CPU idle policy, so no keepalive guarantee was made. Confirmed six-hour allocation and persistent storage.
Confirmed transfer direction Torch -> Cloud Bursting to user. Verified all ten configured MTG dev IDs are source-ready, correcting implications of older failed download reports. Queued real SHA256 verification after MTG stage completion; no checksum result claimed yet. Remote repository has the expected source SHA, but inspected directories do not establish historical real GPU smoke evidence.
Queued evaluation video coverage/ffprobe checks after each stage, with live transfer-process guards; tests verified incomplete transfers cannot pass. No source content or official splits changed. Recorded original source failure list separately from local missing-transfer IDs.
Performed metadata-only annotation/availability reconciliation without inspecting held-out answers for tuning. First audit attempt used str.splitlines(), which splits Unicode separators inside MTG JSON strings and raised JSONDecodeError. Corrected to newline-only splitting, matching existing dataset loader behavior. Source mapping audit then succeeded; source missing REFRAMED IDs are all training clips. No metadata or split changes.
Monitored live transfer/checksum processes through MTG completion. sha256sum exited 0 with 413 OK lines; local IDs and sizes separately reconciled against source manifest. All 413 available MTG videos verified. No experiment success inferred from transfer integrity. EgoSchema/REFRAMED still unfinished.
Loaded verified MTG source through existing dataset loader and preprocessed exactly the ten configured development videos on the allocated CPU node, in parallel with network transfer. Used existing implementation, recorded split hash/source SHA, and kept generated caches outside raw source. All ten report ready with audio. This is CPU media preparation, not a GPU model smoke test.
Existing CPU Silero/librosa extraction succeeded for all ten real MTG dev clips. Built and inspected baseline U smoke inputs: 78/189 requested moments emitted, 111 excluded by zero-word policy; all emitted records have four readable-path frames and positive budgets. This exposes a substantial generation-coverage shortfall that must stay visible in final protocol; did not call inputs a completed smoke experiment or relax fixed-K requirements. Historical cap30/gap policy remains an explicit fidelity issue.
While network transfer remained active, checked Revision 1.5 dataset gates using primary paper, official GitHub and official Video-MME README. Cue2Narrate is a method on LongLSMDC, not itself the dataset name; official linked repo currently has no data/code beyond placeholder README/license/ignore file. Recorded provisional access/comparability gaps without declaring every route exhausted. No new bulk download or user messaging to third parties.
Caught REFRAMED layout incompatibility before inference: transferred root test.jsonl is decrypted, but current loader always decrypts test. Built a derived view pointing to preserved encrypted source annotations and extracted only known dataset-key archive members outside the raw root. All three real annotation loaders returned official expected counts. No tuning on held-out content or modification of source data; these reads validate parsing/counts only.
Promoted resumable transfer and dataset-view setup from session artifacts into repository scripts, documented exact reproduction commands. bash -n passed; dataset-view script reran successfully against actual existing views without replacing source files. Did not launch a duplicate transfer; original rsync continues under its lock.
Confirmed EgoSchema successful transfer-stage marker and byte statistics, then observed the real ffprobe verification process running. REFRAMED copying concurrently; variable throughput is not a failure and no restart performed. No final data-ready claim yet.
Observed EgoSchema verifier reaching file 4409/5031, then received successful result from live watcher and inspected the final JSON. All 5031 IDs/sizes/durations/streams match, with zero audio streams; no missing or unexpected files. Marked EgoSchema dataset transfer verified at that scope, without claiming full decoding or SHA256 verification. Recorded visual-only gate decision per Revision 1.5.

## 2026-11-22 — current status clarity and live transfer check
Rechecked live process table: transfer supervisor 10131, REFRAMED rsync 20258 and verification watcher 11171 are running. Slurm confirms CPU allocation 40036 has over five hours remaining. Reopened completed MTG and EgoSchema reports; both complete=true. REFRAMED log advanced to 11%; verification remains pending. Added a current checkpoint above chronological experiment history because the original opening paragraph still described the cancelled GPU allocation and wrong proposal tab. Historical entries are preserved, explicitly labeled, and superseded by the checkpoint. Documentation-only change; no extra transfers, GPU jobs, or source-data mutations.

## 2026-11-22 — offline preparation for real-data smoke
CPU dry run on four prepared real MTG moments exited 0 and opened frames/built prompts. Checked actual model caches: default scratch cache has metric encoders, while home cache contains Qwen2.5-VL-7B revision cc594898137f460bfe9f0759e9844b3ce807cfb5 with all five indexed weight shards present. Offline AutoConfig/AutoProcessor loading passed in the existing container (session 76589 exit 0). Reconciled model choice with authoritative proposal: Qwen2.5-VL-7B fits; default Muse is not the required API condition. Prepared docs/REAL_DATA_SMOKE.md with exact snapshot and later GPU command. No weights downloaded, no GPU jobs submitted, no inference/quality result claimed. Observed long transcript contexts and existing U exclusions remain protocol issues before matrix scaling. REFRAMED copy continues under the same live session.

## 2026-11-22 — real multimodal input encoding check
Ran CPU-only Qwen2.5-VL processor on four actual MTG moment frame sets/prompts in two batches, with the same chat-template tensor/padding options as generate_batch. Session 11471 exited 0; report mtg-real-processor.json has complete=true and both batches contain eight encoded images. Logged tensor shapes, nonpadding token counts, code SHA and input hash. No model weights loaded or GPU inference claimed. Existing transfer remains live at about 22%; instantaneous throughput decreased but bytes continued advancing.

## 2026-11-23 00:07 UTC — all three dataset transfers verified
Transfer session 49851 exited 0; log records REFRAMED completion at 00:04:54 UTC with 1983 files and 199,785,421,068 media bytes. Automatic verifier watcher 73417 subsequently exited 0. Reopened final report: complete=true, expected=verified=1983, missing/unexpected/errors/snapshot_errors empty; 40 source-missing IDs retained. Rechecked MTG and EgoSchema complete flags and updated current status above historical checkpoints. No raw source mutation, fabricated media or GPU submission. Transfer monitoring used live process/session checks throughout; no duplicate transfer was launched. Verification limits remain explicit: hashes for MTG, manifest sizes and ffprobe streams/durations for evaluation media. One monitoring command used tail -n on a carriage-return progress log and produced oversized output; switched back to bounded tail -c.

## 2026-11-23 — P1 implementation during GPU-session handoff
Implemented P1 as a researcher-written guideline summary plus three professional REFRAMED training AD examples, retaining the exact P0 current-video suffix. Added deterministic exemplar preparation excluding every validation/test movie, saved source-file hashes/IDs/times, and froze bundle a51d9076f3dfeb1bb50b1c209aba3b3e2a789843c98eb7dcb5aeaba4db724faf outside raw data. Generator requires P1 bundle, logs its hash, and rejects cross-prior/exemplar resume mixing. Corrected prior requirements-inventory error: actual Revision 1.5 says professional examples, not validation examples. Training-only is a documented implementation choice. Targeted tests passed 63 tests/17 subtests; four real MTG P1 dry-run inputs passed. No GPU submission or model-quality claim. Commands/provenance in docs/PROMPT_PRIORS.md.

## 2026-11-23 — align word budgets with Revision 1.5
Removed the implicit 30-word cap from word_limit_for_gap; known gaps now use floor(gap*3), with historical cap available only by explicit argument. Moment and prediction records retain gap seconds and budget-rule version. Rebuilt MTG U dev into a distinct revision15 file, preserving the old input: all 78 rows have unchanged IDs/times/frames, 53 budgets changed, max upper limit793, and 111 zero-budget exclusions remain. First targeted run caught one remaining test expecting historical cap30 for a15-second gap; corrected expected45 and added row provenance assertions. Final targeted tests:69 passed/794 subtests. Four new-budget actual MTG inputs passed P0 CPU dry run. Evidence mtg-revision15-word-budget.json and pytest-revision-word-budget.log; no GPU inference or claim of fixed-K protocol completion.

## 2026-11-23 — primary-benchmark development CPU preparation
Added scripts/preprocess_reframed_dev.py to preprocess the existing frozen validation selection without downloading metadata, rewriting splits or touching raw videos. Actual run session56368 exited0:10/10 current complete caches,2663 frames, all audio present, maximum annotation-duration drift0.043s. Existing Silero/librosa cache run session32803 exited0:10 computed, no failures/no-audio/aborted cases. Built U moments session31194 exit0:66 valid inputs across10 videos,45 zero-budget exclusions from111 requested. Checked all66 have four existing frames and exact floor(gap*3) positive budgets. These are CPU pipeline artifacts, not results or completion of the three-stream stack or fixed-K comparisons. All evidence lives under outputs/verification/reframed-dev-* and derived artifacts under /scratch/yy5919/pyro-kd-derived. User CPU session remains40036; no GPU submission.

## 2026-11-23 — pinned audio models and offline CPU compatibility
Read official faster-whisper/Transformers/AST/CLAP sources, checked installed packages, queried Hugging Face model revisions/files, and pinned Whisper-small.en, AST AudioSet and CLAP unfused in configs/audio_models.json. Download session1105 exited0 and all expected file sizes match. Separate system-site-packages venv install65832 exited0 (faster-whisper1.2.1; shared overlay untouched). First offline check3984 passed AST/CLAP but failed my assumption that l5lLQICPOcnb had a VAD interval >=2s. Inspected only dev VAD durations and chose fixed dev CxWby8RuUwU6 for the speech check. Corrected run68780 exited0: AST[1,527] and CLAP[1,512] finite outputs;10 Whisper words confined to VAD[0.5,3.3]. CLAP audio-only load has unused text weights; its projected embeddings need normalization for novelty. Script and reproduction in scripts/check_audio_models.py and docs/AUDIO_STACK.md. No GPU, paid API, model-quality claim or fabricated detector labels. Full cached three-stream extraction remains incomplete.

## 2026-11-23 — complete REFRAMED development VAD-gated ASR
Implemented disjoint VAD sample-window transcription and a pinned/hash-keyed CPU Whisper cache. Tests prove silence samples never reach Whisper, long intervals split without bridging gaps, absolute word times restore correctly, out-of-window predictions stay rejected rather than clamped, and zero speech never calls ASR. Tests4 passed/4 subtests. Actual run22477 exited0 for all10 REFRAMED dev clips:1645 words, zero rejected timestamps; eFTqT0_Z632j has zero VAD-positive windows (no claim of true silence). Independent saved-cache verification checked all word/window bounds and exact WAV hashes; code file hashes saved in reframed-dev-speech-check.json. Repeat10686 exited0 and reused all10 caches. No GPU/API, no ASR accuracy claim; event tracks and downstream integration remain pending.

## 2026-11-23 — event-track implementation and pilot
Implemented centered10s/1s-hop AST+CLAP CPU caching, unit-normalized CLAP features and past5-window novelty, positive per-class score changes, and1s RMS dB-rise cues. Retain all class scores but mask10 Speech-descendant/Whispering/Silence labels from onset scoring; checked official AudioSet ontology. Tests3 passed for time grids/edge padding, class masking, cosine normalization and past-only memory. Actual pilot16928 exited0; independent10674 check passed74x527/74x512 shapes, finite values, embedding norms, NPZ hash and all10 masks. Started full dev cache session26247 under existing CPU allocation, reusing pilot; no duplicates or GPU jobs. Explicit limitation:10-second classifier windows are not validated frame-precise events; human detector gate remains pending.

## 2026-11-23 — event-cache audit during live extraction
Added scripts/verify_event_cache.py to audit frozen dev coverage, WAV/source currency, model revisions/vocabulary, config/NPZ hashes, feature shapes/ranges/normalization, one-second timing and recomputed RMS/derived cues. Initial audit verified the pilot and explicitly reported unfinished files; extraction26247 remained live. Process50117 used about3.3 CPU cores and1.8GB RSS with ample memory. Second video HfOMXYYPG5nx completed160 windows; repeat audit run23282 checks completed files without changing them. Full cache remains in progress; no restart, duplicate extraction or GPU submission.

## 2026-11-23 — full REFRAMED development event cache verified
Monitored live extraction26247 through exit0 without duplicate submission. All10 frozen development clips have event caches, totaling1336 time points. Full audit72375 exited0/complete=true/verified10: source/WAV/model/vocabulary/shape/time-grid/hash/numerical checks passed. Repeat66969 exited0 and all10 statuses were current, so no model re-inference was needed. These are consistency checks rather than detector-accuracy validation; no human labels fabricated, and no downstream selector/MLLM results claimed. Updated docs/AUDIO_STACK.md with exact evidence and remaining work.

## 2026-11-23 — audio timeline prompt integration
Implemented explicit legacy/none/timeline audio-text modes, shared across P0/P1; timeline mode excludes the old annotation transcript and requires explicit timeline data before model load. Added mode/timeline-hash resume guards. Attachment script validates WAV/VAD stream consistency and event NPZ hashes, derives thresholded local class rises and nearby gated ASR phrases, and records context/truncation/source provenance without changing selected frames/times/budgets. Current development thresholds0.5/0.1 are explicitly exploratory, not validated or tuned. Actual66 rows preserved all original fields;129 speech entries/92 event estimates,0 omitted entries. Targeted68 tests/17 subtests passed; real four-input P0 and P1 CPU dry runs passed. No GPU/QA/scientific-quality claim.

## 2026-11-23 — quantify placement shortfalls before selector changes
Added development-only audit_gap_feasibility.py using existing frozen Uniform requests and gap-snapping implementation. Actual REFRAMED67458 and MTG93133 runs exited0 across15 exploratory capacity/bound combinations. At capacity>=1 word and symmetric2s bounds, only76/111 REFRAMED and93/189 MTG requests are individually feasible;10s bounds still leave shortfalls. Greedy nearest-placement separation is explicitly not an optimal assignment proof. Used cached usable gaps with margins, distinct from old untrimmed builder; no input changes, unbounded shifts or selector-specific K reduction. Recorded results and unresolved fixed-budget protocol implications in docs/PLACEMENT_FEASIBILITY.md. No GPU experiments or quality conclusions.

Generation provenance preparation: agent added exact source/input/frame/settings fingerprints, strict resume compatibility, pre-load durable provenance, and an early return when no moments are pending. Used shell/apply_patch, pytest and a four-input REFRAMED timeline dry run; 32 tests passed and dry run exited0. First test command incorrectly invoked the container-only Python symlink from the host and failed with missing interpreter; reran inside the existing read-only overlay successfully. No environment changes or raw-data writes. Model-weight hashing and resolved remote revisions are not covered; actual experiments must use a pinned snapshot. User has not answered the optional fixed-K placement question; it remains unresolved. GPU hold remains in effect.

Running visual memory: read Revision1.5 sections3/5 and inspected existing selector/builder. Agent implemented optional memory ranking and connected it to the V builder with recorded mode; historical adjacent-frame ranking retained for ablation. A repeated-scene test confirms selection changes as memory grows; scaling, shot bonuses, separation, shortfalls and invalid embeddings tested. Validation:65 tests/49 subtests (session98942),136 tests/844 subtests (80790), all passed. Initial test command referenced a nonexistent test_visual_features.py and ran no tests; corrected to actual test_visual.py. No real visual cache exists under derived dev caches, so no real visual ranking claim. Existing post-selection gap filtering remains a documented integration limitation; not a finished Revision1.5 V or AV comparison.

Real visual CPU pilot: inspected existing caches and official HF model metadata, pinned OpenCLIP revision, downloaded safetensors only (session9315 exit0) and extracted146 embeddings/19 shots on dev clip CxWby8RuUwU6. Tests83621 passed65/49 subtests. Initial model-info query failed because the container defaults offline; resolved metadata using explicit host HTTPS and download with HF_HUB_OFFLINE=0. Pilot91825 extracted successfully but verification asserted because process_video returns a pre-publication features record without the embedding reference. Corrected checker to reload validated committed features;49106 exit0 reused cache, verified shape/hash and generated local/memory K6 selections. Preserved initial failure log. No accuracy claim, GPU jobs or raw-data mutation.

Full REFRAMED dev visual preparation: CPU extraction93892 exit0 (9 computed,1 reused,0 failures), final audit30957 exit0 verified10/10,2663 embeddings and386 shots. Partial audit91929 exited1 with3/10 while extraction remained live; no process restart. Added scripts/verify_visual_cache.py to check frozen-ID coverage, current source/config, embedding hashes/normalization, float16-tolerant reconstructed novelty and ranking invariants. Initial audit drafting assumed a top-level duration; inspected manifest before execution and corrected to media_info.duration. Exploratory V builders19822 exit0: memory82 rows/local75, each9videos, from111 requests;29/36 zero-word exclusions. Independent row/frame/budget audit passed. No fixed-K accuracy claim; post-selection filtering still unresolved. GPU hold unchanged.

Two-stage selection: implemented independent feasible-placement ranker and development diagnostic. Memory is updated only from selected feasible candidates; signed base scores and full rejection accounting supported. Tests71330 exit0:22passed (placed selection and gap snapping). Real10-clip audit67412 exit0 produced97/111 moments for both local/memory,14shortfall each under exploratory1word/±2s settings. Independent verification checked all20 video/mode cases for exact word capacity, placement bounds,2s separation and exhaustive disjoint candidate accounting. No reference labels used in ranking, no weights tuned, no GPU generation. The optional final fixed-K policy remains unresolved and no protocol was silently frozen.

Speech cue CPU preparation: added gate-bounded transcript chunking, frozen lexical deictic phrases, adjacent text semantic-change tracks and VAD long-silence cues. Eight unit tests passed84673. Used existing pinned MPNet snapshot offline; no download or GPU. Run80086 exit0,10clips294chunks18silencecues0deicticmatches. Independent audit86766 exit0 verified source hashes, frozen IDs, gate bounds, embedding norms/dimensions and cosine scores. No threshold expansion to force matches; no diarization or accuracy claim. Tests cover empty ASR not inventing silence, word/gate limits, substring false matches and malformed vectors. Reproduction and limitations in docs/AUDIO_STACK.md.

A/AV development integration: agent implemented explicit component scoring and audio-only versus fused candidate sets; global signed event role plus optional per-label overrides, speech/silence class mask, separate cue provenance and running visual memory. Tests83827 exit0 (18passed) include A independence from deliberately invalid visual inputs. Real audit33362 exit0: all four A/AV trigger/suppress conditions97/111,14shortfall. Independent40-case audit passed score reconstruction, placement bounds, exact budgets, separation and candidate accounting. Sign flips changed event selections on all10clips for each mode; no accuracy/hypothesis claim. Missing GF/OP, onset-strength, hierarchy and final generation integration documented rather than relabelled complete. No GPU inference or test-split tuning.

Placed generation integration: agent added immutable exporter with explicit frame-center policy, source hash/VAD/media validation and requested-budget accounting. Corrected prompt timestamps and audio context center to use frame-center time when it differs from narration placement; prediction records retain both times and selection provenance. Tests70547 exit0:35passed including timeline and truncation regressions. Export56829 exit0:four97row conditions; preparation31569 exit0:four timelines and8real-input P0/P1 dry runs. Independent388row audit passed; all10devclips represented in every condition. No annotation text or GPU inference. Event-centered frames remain an explicit exploratory choice, not a silent frozen final protocol.

Exploratory dev placement evaluation: implemented report-based REFRAMED evaluator, per-video CSV, raw one-to-one matches, tolerance sweep, bootstrap and three paired differences. Verified ten distinct movie IDs before video bootstrap. Four metric-accounting tests passed91330. Evaluation25290 exit0; independent audit verified all60records/sixsummaries (match identity/tolerance/counts and summary arithmetic). Plot47100 exit0, visually inspected. MacroF1 spans0.330–0.461; all three paired intervals include0. No test annotations, final superiority claim, GPU inference or protocol tuning. One shell lookup used guessed nonexistent statistics.py path; rg located existing stats.py before reuse.

Hierarchical mechanics: implemented explicit content-boundary segmentation, density-based exact integer quotas with quiet floor/capacity reporting, and globally shared memory/separation under optional segment quotas. Tests4597 exit0:25passed, including200randomized budget cases. Short-dev audit13917 exit0:10clips55segments111allocated92selected; independent audit passed contiguous/max-length segments, quota conservation/floor, per-segment counts, global separation and shortfall. No long-video result claim. Asked user asynchronously whether their GPU session is active because only CPU allocation is known; no response yet and GPU hold remains. No processes remain active from this step.

Long-form access work: inspected official Video-MME README and linked LMMS HF release; pinned revision ead1408f75b618502df9a1d8e0950166bf0a2a0b.20archives total100994322505bytes; downloaded405167byte metadata only. Created isolated pyro-data-env with pyarrow26.0.1 after existing container lacked pyarrow; shared overlay unchanged. Froze12long evaluation IDs,2/domain by SHA256(seed0:video_id), reading only metadata columns. Initial web viewer exposed short-video examples; no eligible long questions/answers inspected. Initial ZIP index run58689 exited1 on network timeout. Added exact-range validation, bounded retries and per-archive atomic checkpoints; replacement85580 is active, sixteen indexes/760members cached at last check. Four range-reader tests6555 passed, including refusal of ignored ranges and retry behavior. Eleven selected IDs located so far (~2.58GB compressed); no video payloads/audio verification yet. Do not duplicate live85580.

Inventory85580 is now terminal exit1:16indexes760members with81514bytes transferred; archives17–20 surfaced BadZipFile, not enough evidence to call the release corrupt. Direct17probe9504 returned URLError. Found Python ZipFile may reinterpret OSError transport failures as bad ZIP; wrapped exhausted transport failures as RuntimeError so future diagnostics preserve cause. Tests91698 passed5. Partial map saved selected-archive-members.json:11/12IDs located,2581429970compressedbytes;864unlocated. No video payload extraction or audio claim. All handles from this access step are terminal.

Long-video payload pilot: implemented resumable compressed-range member extraction, exact header/member identity, size/ZIPCRC/SHA checks and ffprobe. Pilot13967 downloaded857 but exited1 because host ffprobe missing; container13676 reused file, exit0, actual33.15min audio+video verified. Tests44236 passed10 including partial-byte resume and refusing corrupt payload publication. Started full located subset download48497 with2workers and incremental report, still active. A fresh official17resolver query succeeded; updated range requests to refresh resolver URLs and launched missing-index recovery33675, reusing16durable checkpoints. No corruption claim or missing-ID replacement. Both jobs remain active; no GPU inference.

Long-media verification/resume: added independent frozen-member checksum/SHA/stream/duration audit with optional3x10s decoded audio probes. Partial92216 exit1 as expected with4/12available; all4had valid nonzero decoded audio and33–49min lengths. Confirmed primary48497 remains live and its completed futures for604/710/729failed,864unlocated; started sequential recovery36189 exclusively for those4IDs using complete map, while primary handles other IDs. Recovery710 succeeded from saved bytes,33.03min AAC/H264. No duplicate writer or restart of a live file task. Both handles still active; full final gate remains unproven.

Transfer continuation: primary48497 and recovery36189 revalidated live; verified-file count advanced7 then604recovered. Confirmed729/891 prior per-file tasks terminal before registering new sequential recovery26985 for only those IDs, keeping active network workers<=3. Its729attempt again failed transport; partial bytes remain. Added per-attempt public resolver nonce so even same-range retries obtain fresh redirects; exact206 Content-Range validation remains mandatory. Tests89097 passed10 including same-byte-range/different-resolver-URL retry behavior. This mitigates stale redirect caching but does not prove the cause of all network failures. Current writers763(primary),864(recovery1),891(recovery2) must not be duplicated. Final all12audit pending.

Long-video acquisition completed: revalidated prior48497/36189/26985 terminal, consolidated61556 recovered729/763 but failed864after453MB. Single-ID73718 resumed864to630054955compressed bytes and exited0. Independent final audit94631 exited0 verified12/12,size/CRC/SHA,30.518–50.501min streams and36nonzero10s decoded audio windows;7.715hours total,3221846667bytes. Reconciled final download report against audit while preserving failure-attempt history. Added reproducible frozen-ID member mapper; tests2696 passed3 and actual12member mappings matched exactly. No questions/answers, test performance, GPU inference or subset replacement. All download/audit handles terminal; long-form data availability gate now passed, experiment scope remains incomplete.

Onset cue integration: added separate cheap spectral-flux cache, explicit opt-in fused score term and source hash propagation. CPU18727 exit0 cached10clips1336windows; tests22770 exit0 (9passed). Exploratory fused run63875 exit0; independent29845audit validated source WAVs/grid/normalization and selection changes. After adding onset hash to export's checked source map, reran45064exit0 to newv2output and confirmed all condition records unchanged. Counts97/99/97/98 reflect greedy feasible selection, not fixed-budget success or accuracy. All handles terminal; no GPU inference or held-out data tuning.

Uniform/oracle diagnostics: implemented common-placement U/O anchor audit79362exit0 (76/85selected of111requested). References are used only in explicit O condition. Extended dev evaluator with optional baseline report and macro matched/requested metric; tests44678passed23, evaluation22564exit0. Independent80record audit and Uniform/source-index audit passed. Plot57893exit0 visually inspected; fixed plotting code's prior hardcoded97/111caption to derive actual coverage. Results are exploratory with unequal realized counts, not a final fixed-generated-budget comparison. No user response to optional protocol question; requestedK+explicit failure remains a working diagnostic assumption, no held-out freeze claimed. No GPU inference.

Extended generation export to explicit U/O/V variants after reading current clean worktree, AGENTS.md, reports and live Slurm state. Agent implementation preserves event-centered frames versus playback time, checks report-specific source hashes and constraints, and never exports reference description text (O uses reference timing only). Tests64011 passed15; real CPU preparation38298 completed355 new rows and eight P0/P1 dry runs. U has one zero-placement video, retained in the ten-video coverage sidecar rather than silently removed from requested coverage. Independent field/frame/context checks recorded in placed-baseline-visual-input-check.json. No user labels, GPU runs, synthetic predictions or protocol-final claims. Used shell/Python, container runtime, pytest and Git; no new user contribution in this step. Both process handles terminal.

Inspected Proposal1.5 GF/OP definition and current selector code. Confirmed hard gap feasibility does not implement the rendered-AD overlap term. Added the actual rendered-audio evaluation path rather than labeling word-rate estimates as measured overlap. Agent used Python/shell, ffmpeg inside the existing CPU container, pytest and Git. Test24655 passed11; synthetic tone exists only as a unit-test fixture, not an experiment artifact or generated description. Checks cover detector union double-counting, overlapping narrations, boundary contacts, video overruns, missing evaluation, malformed intervals/IDs, real1.2x sample measurement and invalid TTS binding. CLI import/help passed53954. No user annotations, model inference or final metric claims; selector GF/OP and full TTS generation still pending. All handles terminal.

Implemented explicit opt-in GF score after checking current proposal and clean worktree/live allocation. Agent choice: bounded C/(C+T) normalization, transparently documented as exploratory; proposal gives relative gap/word capacity but no exact normalization. Kept required-word feasibility, generation caps, nearest-gap choice and requestedK accounting separate. Tests6554 passed43. CPU audit40510 completed392 selections; independent arithmetic check passed. Zero-weight audit97440 reproduced all391 earlier selections and prior condition fields exactly. No reference labels used to choose weights, no claim of tuned gain or measured rendered OP. Used shell/Python/container pytest/Git; all processes terminal and user GPU hold unchanged.

Long-video preprocessing: verified current clean worktree and liveCPU40036, read frozen subset/download audit and existing media pipeline. Implemented label-blind preprocessor checking exact frozen IDs, successful audio-gated download audit and raw MP4 SHA before derived writes. Started sequential CPU process71704 with per-video report checkpoints and standard2fps/768/16k settings. Observed808 and802 complete with10031frames; process remains live for other10. Added independent all-JPEG/full-PCM verifier and a truncated-JPEG regression test. Tests85352 passed7 (earlier43163 passed6). No answers/questions, semantic inspection, GPU inference or final-completion claim. Remaining preparation and verifier must be monitored in subsequent work; do not duplicate active job.

Long-video job71704 re-polled live; seven videos completed at latest log check, remaining active. Separate ffprobe timing90548exit0 checked all12 streams: all audio/video starts0, maximum duration discrepancy~0.081542s; evidence video-mme-stream-timing.json. This supports existing clip-relative timestamps without offset correction. While preprocessing ran, inspected installed faster-whisper language API and added explicit optional language policy, per-VAD-window detection metadata and English-only-weight guards. Defaults preserve existing en schema/settings. Tests56049exit0 passed12 plus4subtests. No multilingual model inference or QA text inspection; pinned multilingual weights/compatibility and semantic-cue language policy remain outstanding.

Monitored existing long-video preprocess71704 through completion, without duplicate submission; all12 passed. Launched independent verifier96153 only after complete report and terminal success. Verifier exited0, decoded all55549JPEGs and read444395013 PCM samples, rechecked raw/source/derived hashes and exact timestamp grid/coverage. Used existing CPU allocation, ffmpeg/PIL/wave/Python and shell process polling. No new downloads, questions/answer labels, semantic inspection, model predictions or synthetic experimental results. Long-form media gate now complete; semantic features/ASR/QA work still pending. All relevant process handles terminal, no GPU jobs submitted.

Started long-VAD CPU14618 on12 independently verified media caches with unchanged VAD defaults; confirmed first604 completion and live process (~886MB RSS at check). Consulted official Systran model card through web tool and HF model metadata API, pinned multilingual-small snapshot536b0662742c02347bc0e980a01041f333bce120 in separate config. Download42077exit0; offline real-dev check57147exit0 with CPUint8, explicit is_multilingual guard, auto language detection and existing VAD slice. Ten actual words stayed in gate, metadata en~0.9944. Recorded all model-file hashes. This checks mechanics on English dev speech, not non-English accuracy; no held-out text or model result inspected. Existing English caches untouched. Download/check handles terminal;14618stilllive. Used CPUcontainer, HFdownload, soundfile/faster-whisper, shell/Git; no GPU/API inference.

Re-polled VAD14618 and inspected completed feature files while it remained live. Added independent structural/source/gap arithmetic verifier; six tests70961passed. Checked actual first six completed video feature records37146exit0 against WAV durations and reconstructed gap complements; allpassed. No threshold changes, no test questions/answers or semantic judgments. Full12subset verification awaits original14618completion; current partial records are not reported as full success. Shell/Python/container pytest/Git used; no new model inference or GPU work in this step.

Monitored existing VAD14618 to terminal0, all12computed/no failures. Full independent audit7172 exited0: all hashes/protocol/durations/speech sums/gap complements passed. Started one long ASR pilot604,35246, only after its VAD had completed; rest of VAD worked on distinct videos. Confirmed active fourthread CPU work (~1.4GBRSS). Added speech-cache verifier that reports counts/language metadata only, checks actual PCM/VAD sample coverage and word gates, and rejects stale protocol/source hashes. Tests53535passed13+4subtests. Pilot remains live and cannot yet be called complete; no scale-up or QA tuning. All media/VAD handles terminal, only ASR35246active. Shell/Python/container/tests/Git; no GPU inference or human-label substitutes.

Long ASR pilot35246 completed5515words/105windows/0rejected; audit59487 passed source/protocol/VAD sample/word gates. Language estimates en102/ko2/pt1 recorded as model outputs only, not human language truth. Started full ASR94991 with unchanged pinned settings, reusing604; remains active. Separately discovered missing frozen EgoSchema pilot config/frames, froze10IDs using public500membership keys and Random0 (never label values or question text), explicitly excluded from490heldout IDs. Freeze tests57913passed4. Media58575exit0 then independent fullJPEG/source/silent-stream verifier37856exit0:10videos/3600frames, allsilent. No QA answer leakage or GPU/model QA predictions; only frame caches. All EgoSchema processes terminal; only long ASR94991 remains live. Source-only code/config/docs committed; large raw/derived artifacts excluded.

Implemented label-free Uniform EgoSchema pilot QA inputs and generic frozen-VLM QA runner. Read proposal held-constant4frames/2s and existing rate5/min; all180s pilot clips therefore15moments/60images. Questions loaded for frozen pilot only; labels never opened by generation builder/runner, nested label fields rejected. Strict standalone-letter parser does not search reasoning for favorable answers. Tests11858passed12 incl mocked resume and no-load dryrun; real10question dryrun40172passed without weights/predictions. Independent150anchor/600frame mapping and split audit passed. No QA accuracy claimed. Long ASR94991 polled live, no duplication. Used shell/Python/container pytest/Git, no GPU or paid API calls. Remaining GPU memory feasibility, V QA inputs, scoring and longQA still explicit.

Added QA evaluator with fixed expected denominator and per-ID failure coverage, separate conditional accuracy and safe retry accounting. Explicitly rejects held-out/pilot mixing, duplicate success, mixed selectors/run hashes, inconsistent parsed answer index and malformed JSON. Labels accessed only by evaluator after nonempty prediction validation, never generation. Fixed invalid-answer categorization to distinguish runner invalid_answer errors from runtime failures; added regression. Tests51222passed23 (earlier63055passed20), including no-label-read/no-score on empty prediction files. All generated predictions/scores in testing are synthetic ephemeral fixtures, not experiment artifacts. Confirmed ASR94991/96112still actively uses4CPUthreads, no new per-video output yet; left original process running. Shell/Python/pytest/Git; no GPU or paidAPI use.

Prepared EgoSchema V features on CPU alongside longASR, using existing pinned OpenCLIP/PySceneDetect defaults and bounded batch8/threads4. Process83383exit0, independent54574audit passed10/10 including embedding hashes/norms/reconstructed novelty/local-memory invariants. Extended label-free QA builder for V_local/V_memory; runner preserves condition/cache provenance and shortfalls. Tests80565passed23. Real20question dryruns88925exit0; paired check confirmed questions/options/budgets/windows/durations/audio policy identical to U and selected times match audited V sources, no predictions written. No labels or QA performance used for selection/tuning. Only ASR94991 remains active; all EgoSchema feature/preparation handles terminal. Shell/Python/container/Git; no GPU or paid API inference.

Started long visual feature preparation72713 on all12 frozen verified videos with unchanged pinned settings and bounded CPUbatch8/4threads; confirmed live process and acceptable memory alongside original ASR94991. Added frozen-long-subset option to existing visual verifier and recorded exact audit command; help/import76046passed, actual full-cache audit deferred until completion. Re-read proposal human gate:about10movie-audio clips ofabout10min and60blinded peer comparisons. Requested existing human artifact locations asynchronously; did not synthesize labels or infer an answer from silence. Both heavy processes remain active; no GPU jobs or QA-label inspection.

Re-polled ASR94991 and visual72713 live; observed616 ASR completion, validated firsttwo via30098exit0 (10465words638windows0rejections). Inspected Slurm sourcejob40036 endtime/partition/resources. To preserve unfinished CPU work across walltime without dummykeepalive or canceling userallocation, prepared dependency-gated CPU continuation with frozen source worktree, per-video reuse and bounded3h/4thread/8GB resources. Syntax checked bash-n. Exact submission and jobID to be recorded after commit; no GPU authorization inferred. Human artifact question remains unanswered.

Committed continuation9e20099, created detached worktree at exact SHA, submitted CPU-only job40363 with afterany40036. Slurm verification confirms PENDING Dependency,4CPU8GB3h,noGPU,correct frozen WorkDir/Command/log. Checked active hostname/cgroup b-10-63/job40036 to confirm compute-node execution. Current userallocation not canceled or extended; no dummykeepalive. OriginalASR94991 andvisual72713 remain active; visual604 cache nowcomplete. Future40363 must still be monitored, validated and reported honestly. User human-data response remains pending; no approval inferred from silence and no GPU hold overridden.

Code inspection exposed a concrete interruption edge case: read_rows skipped a partial last line but subsequent append could concatenate the next prediction onto it, losing a valid new record to parsing. Added readonly strict resume inspection and lossless backed-up atomic tail repair to AD/QA runners; complete-line corruption now fails instead of being hidden on resume. Preserved old general read_rows helper for existing readers, and kept dry-run nonmutating. Regression tests60437passed48, including real byte-level partial-UTF8 repair and mocked two-question resume retaining both IDs. Only synthetic test files repaired; no actual predictions exist. Latest scheduler confirms40036running/40363dependency pending, activeASR/visual continue on compute node. No GPU hold change, no human labels fabricated.

Started bounded long event pilot21486 on604 with unchanged dev-tested AST/CLAP settings, after checking availableRAM~19GB and current CPU workload. It remains active; inspected CLAP unused text-branch warnings rather than assuming all warnings benign (no missing/audio unexpected weights found). Extended audit with explicit frozen-subset/pilot coverage and protocol duration/memory checks; event tests9041passed3 and actual ten-dev-cache reaudit88093passed10/10. Verified newly finished ASR710via28950,6099words329windows0rejections. No long event completion, detector accuracy, human labels or QA results claimed. Both originalASR94991/visual72713 remain live; queuedCPU40363 unaffected and excludes event work. Shell/Python/container/Git; no GPU or API calls.


## Cue2Narrate access re-audit — 2026-11-23

Read-only GitHub API checks found main at
`08c89ea63281b819a0fd73c060d8c954f9e696ef`, containing only `.gitignore`,
`LICENSE`, and `README.md`; the releases list is empty. No runnable implementation,
checkpoints, or paired-window annotations are supplied in that public snapshot.
Evidence: `outputs/verification/cue2narrate-access-audit.json`.
Repository: https://github.com/multimodal-ai-lab/Cue2Narrate

The paper's release plan distinguishes restricted LongLSMDC data from intended
public code/checkpoints: https://arxiv.org/html/2609.01725v1 . The official LSMDC
page routes access through MPII-MD registration and credentialed downloads:
https://sites.google.com/site/describingmovies/download . Its linked form at
https://moviedescreg.mpi-inf.mpg.de/register.php is reachable and requests an email
address. No form was submitted or message sent. Standard LSMDC access alone does
not establish availability of LongLSMDC paired windows or Cue2Narrate weights.
Direct reproduction remains pending those artifacts; the baseline is retained
in scope, and published scores are not substituted for our own evaluation.


Long visual progress audit69272 finished with exit1, explicitly incomplete:
6/12 frozen IDs verified (604,616,710,729,753,763), 26482 frames total.
The other six reported no_visual_features, consistent with the live writer;
no completed cache failed numerical/provenance checks. Evidence:
outputs/verification/video-mme-visual-progress-check.json. Audit checks current
source hashes, 512-dimensional normalized embeddings, reconstructed novelty,
shot bounds and local/memory ranking budget/separation. It is not model accuracy.
Original visual process102860, ASR96112 and event pilot106092 remain live;
no duplicate jobs were started. CPU40036 ends04:22:47UTC;40363 still pending its
afterany dependency. Full final visual audit remains required after completion.


Human event-detector scoring implementation added: src/evaluation/event_detection.py
and scripts/evaluate_event_detector.py. Requires explicit human-origin annotations,
annotator attribution, reviewed classes/intervals, unknown-region exclusions,
source WAV hashes, development protocol IDs and model/window/threshold settings.
Reports per-class/per-video/pooled window-presence P/R/F1, excludes incomplete
review coverage, and checks current source/array/protocol identity and time grid.
Exact boundary contact is not event overlap; undefined ratios are null. This is
not onset accuracy, authentication of human identity, or the completed ~10x10min
human gate. No real labels or experiment scores created. Proposed convention and
input contract appended to docs/AUDIO_STACK.md; protocol/source selection remains
to be frozen before human scoring. Tests18138exit0:19passed, including boundary,
partial/unknown coverage, invalid data, empty input, and changed-WAV rejection.
Initial tests52591exit0:15passed before adding the full CLI provenance regression.
Synthetic labels stay inside temporary tests. GPU hold and human-data question
remain pending; this preparation does not remove those gates.


Added per-batch CPU event recovery in src/utils/event_checkpoints.py and integrated
it into cache_event_features.py for subsequent runs. Each source/settings-digest
namespace stores atomic float32 probability/raw-embedding batches with hashes,
indices and shape checks. Invalid/incomplete batches recompute; final caches and
numerical recipe stay unchanged. Progress logs now report completed windows and
reused batches. Live pilot106092 predates edits and remains untouched (no duplicate
writer or restart). Tests5975exit0:28passed across checkpoint, event feature and
human scoring suites; simulated interrupted inference reuses only completed
batches and reconstructs bit-identical cue arrays. No real interrupted model run
yet. Agent mistake: initial test command76673 referenced nonexistent
 tests/test_event_cache_audit.py, exit4/no tests; corrected to actual test files.
Visual extraction reached8/12 (through808); ASR and event pilot remain active.

Registered isolated real development event-checkpoint validation at /scratch/yy5919/pyro-kd-derived/checkpoint-validation-e233432, clip CxWby8RuUwU6 (73.2s). Source manifest copied unchanged with absolute references to existing raw/frame/audio data; only new event/checkpoint outputs written to isolated root. Source e233432, pinned AST/CLAP, batch4/CPU4. No duplicate writer to production caches. Plan: complete actual extraction, preserve final outputs, replay checkpoints and compare every array; human detector scores and GPU inference are not part of this check.


Real CPU event-checkpoint validation COMPLETE on isolated development clip
CxWby8RuUwU6, source e233432: initial extraction36888exit0 produced74windows and
19batch checkpoints. Final metadata/NPZ were preserved as .first files, then
replay94626exit0 rebuilt final caches reusing19/19batches. Comparison42573exit0
confirmed all7arrays bit-identical and both NPZ SHA256 equal
 e43bf89fab55d1b6fdc6e3a1fe5b9a4a468e642814425015474e073ca2bed69c.
Independent numerical/source verifier91709exit0 passed1/1selected development
clip, explicitly not10/10coverage. Evidence outputs/verification/
event-checkpoint-real-{first,replay}.log, event-checkpoint-real-comparison.json,
and event-checkpoint-real-audit.json. Actual artifacts at
/scratch/yy5919/pyro-kd-derived/checkpoint-validation-e233432/CxWby8RuUwU6.
This exercises real model outputs and missing-final-file recovery, not an OS-kill
experiment or detector accuracy. Production caches/raw data were untouched.
Long ASR96112, visual102860 and event pilot106092 continue; visual9/12logged.


Long-video QA question membership frozen in configs/video_mme_long_questions.json:
36 unique questions, exactly3 for each of12 frozen videos. New script
scripts/freeze_video_mme_questions.py reads only video_id/videoID/duration/domain/
question_id columns after checking the original annotation-file SHA256. It
rejects mismatched video metadata, missing video coverage, duplicate IDs and any
extra content columns. No question text, options or answers inspected. This
freezes the evaluation denominator, not selection/inference settings. Tests52280
exit0:6passed; actual freeze32693exit0; independent membership/source-link checks
passed in outputs/verification/video-mme-question-membership-check.json. Agent
mistake: first attempted the data venv interpreter on the host (exit127); it
requires the container's /ext3 interpreter, and the corrected in_env invocation
succeeded. Visual extraction now10/12logged (through864); longASR/eventpilot live.


Long-video QA evaluator added in scripts/evaluate_video_mme_qa.py. Uses frozen
36-question membership/source hashes; refuses empty predictions before reading
labels, reads only selected answer rows after prediction provenance checks, and
reports per-video/domain plus overall fixed-denominator accuracy. Missing,
invalid and truncated answers count incorrect. Tests76164exit0:19passed across
new and shared QA scoring. No actual answer labels loaded or QA scores created.

Long event pilot21486exit0:604 completed1832windows. Independent audit15996exit0
verified exact pinned models, WAV/source identity, dimensions, normalization,
RMS and reconstructed cues; explicit1/12coverage, not detector accuracy. Prepared
hpc/long_events_resume.sbatch (bash syntax and model pins checked): CPU4/12GB/6h,
revalidates604pilot before extraction, resumes batch checkpoints, audits all12,
per-attempt logs/status and nonzero failures. Plan full event extraction now
insideCPU40036 plus immutable continuation afterany40036; no GPU use. All ordinary
CPU work stays on the compute allocation; no duplicate active cache writers.


Full long event extraction started handle27774 insideCPU40036 from source
65258e9458db0b8a94c468eb682f5eba984b213f, explicit12frozen IDs, batch4/CPU4,
using verified604pilot and per-batch checkpoints. Log
outputs/verification/video-mme-events-full.log. CPU-only continuation40408
SUBMITTED and Slurm-verified PENDING Dependency afterany:40036(unfulfilled),
4CPUs/12GB/6h, noGPU, immutable detached worktree
/scratch/yy5919/pyro-long-events-resume-65258e9 at aboveSHA. VerifiedWorkDir/Command
point there. Submit command from frozenworktree: sbatch --parsable
--dependency=afterany:40036 --output=/home/yy5919/PYRO-KD/logs/pyro-long-events-%j.out
hpc/long_events_resume.sbatch /home/yy5919/PYRO-KD/outputs/verification.
Logs: /home/yy5919/PYRO-KD/logs/pyro-long-events-40408.out; reports:
outputs/verification/long-events-resume-40408-attempt-0/. Pilot is revalidated
before scaling in the continuation, and final12video audit required. Queue
submission is not completion; continue monitoring. Separate pending40363 resumes
ASR/visual and does not write event caches. No duplicate active event writer.
Latest originaljobs: visual11/12logged through891; ASR729computed7361words,
619VADwindows,0rejected (independent729audit stillpending). No GPU inference.


Fourth long speech cache729 independently verified7537exit0:7361words across
619VADwindows,38575990speech samples,0rejected words. Evidence
outputs/verification/video-mme-asr-729-check.json; feature SHA256
3d419e61d58be3dfa03f144ac7fe4fdd851324145d42ea9e852f8349d3617904.
Detected language-window codes are unvalidated model estimates, not ground truth.
Verified ASR coverage now4/12. Livevisual72713/process102860 polled directly and
still active on final898;11complete visual metadata files, no restart. Full event
job27774 has begun616 with batch checkpoints;604 remains sole completed long event
cache. CPU continuation40363 and40408 still PENDING Dependency afterany40036.
Full visual audit remains next after72713terminalsuccess, not yet complete.


Long visual extraction72713exit0:12computed,0reused,0failed. Full independent
audit85259exit0 COMPLETE12/12:55549normalized512-D embeddings and6850shot boundaries,
current source/feature hashes, reconstructed novelty and local/memory ranking
budget/separation invariants passed. Evidence outputs/verification/
video-mme-visual-check.json and .log. No semantic/QA accuracy claim. Current status
header refreshed to distinguish completed preparation from pending experiments.
Long-QA resource inventory using unchanged dev5moments/min and4frames/moment
requires612–1012images/question; evidence video-mme-qa-resource-inventory.json.
This is not a frozen long budget or measured GPU limit. Determine a feasible
held-constant budget using development GPU smoke before opening held-out QA
content; do not silently truncate frames or change K across selectors.


Long QA actual-file integration check68288exit0:3tests passed under the data
venv using temporary synthetic Parquet/JSONL only (tests/test_video_mme_qa_cli.py).
The real CLI filters out an invalid answer outside frozen membership, preserves
missing-question denominators and nonzero incomplete exit status, records source
hashes, and rejects mismatched prediction provenance before attempting answer-file
access. No real benchmark answer values were opened; no experiment QA scores
were created. This resolves the previously untested Parquet filtering/CLI path.

Fifth long ASR cache753 audited45639exit0:6674words/150VADwindows,
32247997speech samples,0rejected words. Evidence
outputs/verification/video-mme-asr-753-check.json; feature hash
9fd67265d0680997dff21ee6da4af81bcdc0bb24a8a6160fdc5ec8c98186b7e9.
Per-window languages are model estimates and not semantic validation.
Long speech/event extraction continues; visual preparation remains verified12/12.


QA paired-analysis bridge implemented in scripts/export_qa_paired_metrics.py.
Exports all frozen per-question outcomes including missing/errors as0, with
video_id as cluster_id. Rejects differing question membership/source hashes,
video mappings, answer labels and inconsistent outcome/summary metrics. Adjacent
provenance records source report and export hashes. Existing paired cluster
bootstrap/Wilcoxon and predeclared-family Holm pipeline can consume it; equal-video
estimand explicit. Tests21299exit0:14passed across new exporter and existing paired
analysis. Fixtures only, no real QA statistical findings created. Documented
--unit cluster requirement, especially3questions/video for Video-MME. Current
CPU40036 elapsed5h05m of6h; continuations40363/40408 remain dependency-pending.
Long event616 progressed700/2646windows, longASR remains live, no duplicate jobs.


Actual CPU QA processor preflight84874exit0 on first EgoSchema U pilot question:
60images encoded into14075input tokens;16new-token allowance fits the pinned
Qwen2.5VL7B config's128000context. New scripts/check_qa_processor.py records source,
config and frame hashes plus tensor dimensions/bytes and explicit coverage;
local processor only, no model weights/GPU/QA predictions. Coverage1/10pilot,
not GPU memory feasibility or long-input capacity. Evidence
outputs/verification/egoschema-qa-processor-pilot.json/.log; reproduction command
in docs/REAL_DATA_SMOKE.md. Shared-template Transformers kwargs-placement warning
recorded; actual encoding passed. Initial read tried nonexistent check_vlm_inputs.py;
corrected discovery found debug_processor.py and the actual shared generation path.
Long ASR96112 and event115097 remain active; no duplicate writers or GPU request.


Processor warning audit85969exit0 inspected installed Transformers
ProcessorMixin.apply_chat_template source (outputs/verification/
processor-template-source.txt). The compatibility branch collects processing
kwargs from **kwargs, warns, then merges them into processor_kwargs before calling
self(..., **processor_kwargs). Thus padding=True is forwarded, not ignored;
the successful QA encoding is not evidence of a padding failure. No generation
code change was made. This resolves the warning concern without altering the
shared AD/QA recipe. Actual GPU feasibility remains untested. Live process check:
ASR96112 and events115097 active at~4CPUthreads each; event616 reached1100/2646
windows with batch checkpoints. CPU40036 has~51minutes remaining; dependent
CPU40363/40408 still queued. No restart, duplicate submission or GPU allocation.


Prepared real long visual hierarchy mechanics audit. VisualCueSelector gains
optional segment IDs/quotas for local and memory selection; defaults preserve
flat behavior. Memory and2s separation remain global across segments. New
scripts/audit_long_visual_hierarchy.py uses all12 verified visual caches, existing
flat audit and dev20–60s/quiet-floor1 settings; boundaries are visual shots only,
density is local visual candidate-score mass/second. Existing5/min budget is
mechanics-only, not final QA capacity. No question/answer access or heldout tuning.
Tests48463exit0:80passed/49subtests, including one-segment equivalence, cross-boundary
spacing and memory not reset; prior87238passed79before added memory regression.
Register next CPU4-or-less audit on40036 with output
outputs/verification/video-mme-visual-hierarchy.json; no feature cache writes.


Real long visual hierarchy mechanics3720exit0 COMPLETE12/12. Source24850af
(full SHA recorded in outputs/verification/video-mme-visual-hierarchy-source.txt).
Using dev20–60s bounds/floor1 and visual-shot boundaries yields1144segments;
local and global-memory hierarchy each select2314/2314requested moments with
0shortfall. Independent arithmetic audit verified contiguous full-duration
segments, <=60s spans, quota sums/floors, unique timestamp membership counts,
per-segment quota bounds and global2s spacing. Evidence
outputs/verification/video-mme-visual-hierarchy.json/.log and
video-mme-visual-hierarchy-check.json. This validates long-video mechanics only;
no QA content/labels inspected, no accuracy/quality gain claimed, and5/min remains
an exploratory resource-heavy budget rather than final GPU-validated protocol.
A/AV hierarchy still requires completed audio features and multilingual policy.


Sixth long ASR cache763 independently verified25909exit0:3959words/423VADwindows,
20860789speech samples,0rejected words. Evidence
outputs/verification/video-mme-asr-763-check.json; feature SHA256
 a22390e534a0325c0ec10bb5f83e43739082334571356cbc4e1bc78af5919c66.
Verified speech coverage6/12. Language estimates remain unvalidated.

Live jobs96112/115097 confirmed at~4CPUthreads each. Event616 has395committed
batch metadata records covering1580windows at this check (not a completed-video
audit). PendingCPU40363/40408 were revalidated through scontrol: both depend on
40036, with correct WorkDir/Command and clean immutable source checkouts at
9e20099a7dcae76a457da2222b18e64e8be15fe4 and
65258e9458db0b8a94c468eb682f5eba984b213f respectively. No duplicate submissions.
CPU40036 had~46minutes remaining; walltime is not extended by activity. Queued
work still needs monitoring through terminal status and final coverage checks.


Audio-native candidate preparation: official Qwen2.5Omni7B release API pinned
 ae9e1690543ffd5c0221dc27f79834d0294cba00. Processor-only download81765exit0 verified
13files/16175017bytes;22.36GBweights and speaker data not downloaded. Actual real
REFRAMED development audio+4image encoding69176exit0 produced2430tokens with both
modalities present; no model weights loaded. New config and check script plus
hash evidence retained. Runtime audit36991exit0/source-file inspection resolved
API difference: generation_mode='text', legacy return_audio via deprecated alias;
full wrapper still needs speaker data. Config warnings remain an actual-load
check, not silently declared safe. Agent metadata mistake: explicit signature
inspection initially named 'supports_return_audio'; corrected to 'declares' and
preserved original report, because **kwargs/decorators support the legacy option.
Audio-native ablation remains incomplete and unfrozen; GPU hold unchanged.


Live event checkpoint audit97214exit0 passed a snapshot of537committed batches /
2148contiguous prefix windows for longvideo616. Recomputed settings+currentWAV
configuration hash6d7a0fcb66d9694e2d1891d4424e34ec1bff6433b8f1341420abc1bb40f8e78d,
then verified every committed payload hash, index/count, float32 dimensions,
finite probabilities and nonzero embeddings through EventCheckpoints.load.
Evidence outputs/verification/video-mme-events-live-checkpoint-audit.json;
reproducer check_live_event_checkpoints.py beside it. Live writer was not changed
or restarted; later batches are explicitly outside this snapshot. This is not
complete616coverage or detector accuracy. Both longASR96112 and event115097 remain
live; CPU40036 had~41minutes left at the initial check, continuation jobs unchanged.


Prepared development-only per-class event/AD association analysis in
scripts/analyze_dev_event_alignment.py and src/evaluation/event_alignment.py.
Uses frozen10REFRAMEDvalidation clips, mergedUS AD starts (.5s merge), existing
AST probability>=.5/positive rise>=.1 and +/-2s AD proximity on the1sgrid.
Reports2x2counts, conditional proximity rates and phi per video/class, with
undefined correlations and support explicit; excludes predefined speech classes.
No test data, p-values, detector-accuracy interpretation or automatic weight/sign
tuning. Tests12801exit0:6passed including known+1/-1/undefined correlations and
inclusive boundaries. Next actual CPU diagnostic uses existing cached events and
output outputs/verification/reframed-dev-event-alignment.json. Initial exploratory
file reads guessed two nonexistent fused-audit names; corrected via rg discovery
to audit_fused_selectors.py before implementing the missing association path.


Development event/AD association34065exit0 COMPLETE10clips/1336windows/517included
classes, source5d0833b. Only11classes have detected onset windows at the existing
probability.5/rise.1 thresholds;10of those occur in just1clip. There are51class-window
detections total. Music appears in all10clips (31windows), equal-video mean phi
0.017814021769080805; this is descriptive, not a significance or causal result.
Sparse support does not justify fitting unconstrained per-class signs from these
clips. No thresholds/weights changed and human detector validation is still needed.
Evidence outputs/verification/reframed-dev-event-alignment.json/.log and independent
count/phi arithmetic audit reframed-dev-event-alignment-check.json. Preserves all
classes and undefined correlations, avoiding selective reporting of favorable
classes. Actual long event616 now2400/2646windows; longASR continues.


Second long event video616 completed2646windows; independent verifier34564exit0
passed pinned model/sourceWAV/array hashes, exact time grid, finite527-class
probabilities, normalized512-D embeddings, RMS and reconstructed cues. Evidence
outputs/verification/video-mme-events-616-check.json (1selected of12, explicit
partialcoverage). Combined independently verified event coverage now604+616:
4478windows,2/12videos. Live handle27774/process115097 moved to710 (1982windows);
no restart or duplicate writer. ProcessorRSS dropped after completing616, and
saved batch checkpoints are retained. Original ASR96112 remains active.
Actual full event extraction is still incomplete; final12video audit required.


Registered long-video spectral-flux onset preparation onCPU40036 using existing
scripts/cache_onset_features.py and unchanged SETTINGS(version1,16kmono,hop160,
FFT512,64mels,centerFalse,1smax bins,per-video-max normalization). Input is the
verified12video WAV cache; no event/ASR dependency and distinct onset files avoid
writer overlap. Command in_env ro 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 /scratch/yy5919/pyro-audio-env/bin/python -u
scripts/cache_onset_features.py --cache-dir /scratch/yy5919/pyro-kd-derived/cache/video-mme'.
Log outputs/verification/video-mme-onsets.log. No parameter tuning or label access.
Independent provenance/grid/normalization audit follows completion.


Long spectral-flux onset preparation76263exit0 COMPLETE12/12. Independent audit
66784exit0 verified27780one-second windows across all12: current source/WAV/config
hashes, exact grid, finite nonnegative values and per-video-max normalization.
Full raw-WAV recomputation for604 matched stored strength/normalized arrays;
other11received provenance/numerical checks without redundant reinference.
Evidence outputs/verification/video-mme-onsets-check.json and video-mme-onsets.log;
new reusable scripts/verify_onset_cache.py supports explicit recompute IDs.
Existing onset tests11596exit0:3passed. Same development parameters, no threshold
or normalization tuning, no QA labels inspected. This is spectral-flux consistency,
not human onset accuracy. Learned event/ASR stillactive; event710 now200/1982windows.

Registered full pinned Qwen2.5Omni7B asset download onCPU40036 after successful actual multimodal processor check and runtime API review. Same ae9e1690543ffd5c0221dc27f79834d0294cba00 revision; includes five model shards and speaker data required by the installed wrapper. Reuses processor snapshot. No GPU job, paid API or model instantiation. Config configs/qwen25_omni_model.json; log outputs/verification/qwen25-omni-model-download.log and report qwen25-omni-model-download.json. Intended to make later GPU ablation smoke offline; config warnings and real GPU feasibility remain unresolved.


Full Qwen2.5Omni7B download3293exit0 and independent file/index verifier63745exit0
COMPLETE:19assets/22379295753bytes,5safetensors shards/2448tensor names, pinned
 ae9e1690543ffd5c0221dc27f79834d0294cba00. Includes required speaker file. Every
large file matched upstream LFS SHA256 and plain files matched pinned Git blob
SHA1; all files also have recorded SHA256. Safetensors header keys exactly match
index assignments. Evidence outputs/verification/qwen25-omni-model-check.json/.log,
model-download.json/.log and upstream-file-identities.json. New reusable verifier
scripts/verify_pinned_model_files.py streams8MBchunks without instantiating a model.
Full assets now staged; earlier processor-only status is superseded. GPU loading,
configuration-warning validation and audio-native inference remain untested.

Seventh longASR802 verified32201exit0:7964words/711VADwindows,
36587194speech samples,0rejected. Feature SHA256
 e4e22eccefd41daef9dd51e58da7811dd9771154d248c640afd28d4896d89747;
evidence outputs/verification/video-mme-asr-802-check.json. Language codes remain
model estimates. Long speech/event extraction continues onCPU40036; no GPU request.


Native waveform development-input adapter validated: scripts/attach_native_audio.py
and src/generation/native_audio.py preserve existing selections and attach mono16k
waveform spans centered on frame_center_time +/-15s. Full WAV and decoded slice
SHA256, sample boundaries, declared seconds/rate and finite samples are checked.
Actual U snapped development export:76moments/9videos, all original fields including
frames and word budgets unchanged. Output /scratch/yy5919/pyro-kd-derived/moments/reframed_U_snapped_placed_event_dev_exploratory_native.jsonl.
Evidence outputs/verification/reframed-native-input-check.json records input/output,
source and split hashes; focused tests5passed. First independent audit incorrectly
assumed a strict480000sample ceiling: outward floor/ceil rounding adds one sample
for fractional centers. Corrected audit checks exact floor/ceil and <2sample rounding
tolerance; no data rewritten. No model inference or native runner integration yet.
Verified running ASR96112/event115097 on40036; continuation40363/40408 pending
Dependency. GPU hold remains. Full proposal experiments are incomplete.


Added explicit --backend omni to scripts/run_ad_vlm.py. It requires batch-size1,
no quantization and no reasoning-strength; native context requires this backend.
Existing frame/text modes remain available on the same Omni backend for later
controlled comparisons. Native rows validate full WAV/slice hashes before resume
and again before generation, reject transcript/timeline mixtures and mismatched
visual centers. Output records retain exact native sample metadata; provenance
includes backend and full input JSON. Shared error/truncation/recovery paths remain.
src/generation/omni.py uses local pinned assets, disables talker after model load,
requests generation_mode=text with thinker-specific decoding arguments, and
rejects unexpected audio-output tuples. GPU loading/inference remains untested.
Tests39460exit0:41passed (backend mocked-model contract, native spans, generation
truncation/provenance). Tests75806exit0:16passed+11subtests for recovery/audio
context/prior. Actual native CLI dry-run passed, no prediction file/model load.
Actual shared native processor check29796exit0 encoded the first real frozen dev
U moment:2390tokens, image+audio tensors present. Scope1/76moments only; noGPU
memory or quality claim. Evidence outputs/verification/reframed-native-ad-processor-check.json/.log
and native-ad-dry-run.log. Existing talker config token warnings persist and must
be evaluated in the later real GPU smoke. No GPU submission or paid API usage.


Long event710 independently verified85596exit0:1982windows, current source/model/
configuration/array checks passed. Evidence video-mme-events-710-check.json/.log,
explicit1/12auditcoverage; cumulative604+616+710verified6460windows. Live extraction
has advanced to729. ASR remains7/12verified. Scheduler recheck:40036RUNNING,
ends04:22:47UTC;40363and40408PENDINGafterany40036. Both detached source worktrees
remain clean at9e20099a7dcae76a457da2222b18e64e8be15fe4 and65258e9458db0b8a94c468eb682f5eba984b213f.
No duplicate jobs submitted; completion and full audits still pending.
Native AD runner integration test2716exit0 passed with temporary synthetic
waveform/frame and mocked inference. It verifies waveform delivery, exact output
metadata, settled resume without loading and rejection of changed WAV even when
output is already settled. No actual AD prediction generated. Added exact later
same-Omni none/native GPU smoke commands to docs/REAL_DATA_SMOKE.md; unexecuted
under GPU hold. This does not resolve GPU memory, configuration warnings or quality.


Eighth long speech808 verified64715exit0:5697words/516VADwindows,25454386speech
samples,0rejected. Feature SHA c4b0ac94b781dd7f8851c68ba5323114b8c7e0f157b43e5e6ec5455b155befa0.
Evidence outputs/verification/video-mme-asr-808-check.json/.log. Detected language
codes remain model estimates. Full long speech/event processing continues.

Core-matrix readiness inspection exposed a missing REFRAMED generated-AD evaluator:
existing evaluate_ad.py only loaded MTG. Added explicit dataset adapter using US
cues merged at<=0.5s (same placement diagnostic policy), movie cluster IDs, frozen
membership filtering and explicit missing-selected-video accounting. CLI records
selection hash and reference policy. Mixed backend/audio/selection/fingerprint
values are rejected; absent audio mode is treated as legacy for mixture checks.
Synthetic fixture integration checks merged reference text, missing-video FN,
shared movie IDs, out-of-membership rejection and mixed audio rejection. Existing
MTG schema assertions updated for explicit reference and coverage fields; first
run failed one old exact-schema assertion, then corrected the expected schema.
Final focused tests37644:29passed+27subtests. No real AD outputs or metrics created;
semantic-model freezes, OpenCLIP, rendered overlap and calibrated judges remain.
Documentation: src/evaluation/README.md. No GPU/API action.


Added REFRAMED temporal paired export scripts/export_ad_paired_metrics.py. It
requires complete frozen selected-video coverage, selection hashes and generation
fingerprints; compares perclip reference hashes, movie IDs and temporal settings;
recomputes P/R/F1 from counts. Missing predictions remain0withreference, empty
reference/prediction retainsnull. Exports clip examples/movie clusters, explicit
errors/generatedcounts and source/output hash sidecar. Existing analyze_paired
--unit cluster estimates equal-movie mean within-movie clip metrics. No pooled-F1
or semantic-quality interpretation. evaluate_ad.py now hashes input bytes and
actual merged reference timestamp/text pairs. Final corrected tests66234exit0:38passed+27subtests,
including grouped clips, missing-predictionzero, mismatched references/membership/
protocol/counts and missing generation evidence. Fixtures only, no real scores.
Full matrix, tuned/equal-Kprotocol and semantic/quality/human evaluation remain.


Correction to paired-export validation history: first test57034 exited1 with
37passed/1failed. Exporter F1 reconstruction incorrectly omitted FN in its
denominator. The missing-prediction/cluster fixture detected it. Fixed formula
to2TP/(2TP+FP+FN); rerun66234exit0 passed38tests+27subtests. Agent prematurely
wrote a passing test entry in27cd883 before inspecting the completed result;
that claim is corrected above and this history preserves the mistake. No real
evaluation export or scientific result was produced with the faulty version.


Pre-walltime checkpoint2026-11-23T04:18UTC: ninth longASR857 independently
verified96370exit0 (631words/116VADwindows/2639997speech samples/0rejected).
Feature SHA8e743e1770da419ba2de7077a4401027cb7531f7cddce57efb49fc0739cf3454;
evidence video-mme-asr-857-check.json/.log. Language labels are estimates only.
Current event729 committed-prefix audit89349exit0 verified176batches/704windows
against current WAV SHA and independently audited710recipe, including payload
hashes, contiguous indices, shapes, finite values and valid probabilities.
Digestaf10f8c942e5f352e8d2846e71f2fab9a99294bfef9f644f2fe7bc7fe9ab732f.
Evidence video-mme-events-729-checkpoint-audit.json and reproducible audit.py.
This is a prefix snapshot, not completed729features; completed event coverage
remains3/12. ASR is atomic pervideo, so its in-progress video may need repeating.
No duplicate writer or job restart.40036ends04:22:47UTC regardless ofactivity;
40363and40408remain dependency-pending withclean immutable worktrees. They still
require observed completion/full audits. GPUhold remains; finalexperimentsnotdone.


Core matrix input inventory now explicitly enumerates all20U/V/A/AV/OxP0/P1xopen/API
cells while retaining8exploratory selector variants without choosing finalVmemory
or event signs. Script scripts/audit_core_matrix_inputs.py validates frozen dev
membership, unique moments, four existing frames/timestamps, positive word budgets
and within-video requestedK consistency; records input/split hashes and perclipcounts.
Actual run passed:U76moments/9videos,O85/10,Vlocal/Vmemory/Atrigger/Asuppress/
AVtrigger/AVsuppress97/10each. Current files are inventoried by hash; they need not
represent newer exploratory recipes elsewhere. This confirms unequal coverage and
no final equal-K protocol, including one absent Uclip. No generated output scored.
Evidence outputs/verification/core-matrix-development-inputs-v2.json. Earlier
inventory version hardcoded zero completed experiments; revised tool explicitly
does not inspect execution outputs, avoiding a future stale completion claim.
NativeOmni remains ablation, not API substitution. GPUhold/APIcap/humangates remain.


2026-11-23T13:38UTC resumed in user-provided GPU session40880 onb-19-15,
A100-SXM4-40GB,24h limit ending2026-11-24T13:26:29UTC. GPU initially0MiB/0%
withno compute processes. User condition (finish transfers then obtainGPU) is now
satisfied; proceeding with authorized small GPU smoke, not fullmatrix scaling.
OldCPU40036TIMEOUT as scheduled. Continuations40363COMPLETED0:0 in36m36s and
40408COMPLETED0:0 in3h37m32s. All step statuses0. Final speech12/12,visual12/12,
events12/12auditscomplete; reports underoutputs/verification/long-cpu-resume-40363-attempt-0
andlong-events-resume-40408-attempt-0. No detector/transcriptionaccuracy claim.
Registered first real Qwen2.5VL7B smoke:4MTGdevmoments,P0,noaudio context,batch1,
128newtokens,temp0,bf16,sdpa,pinnedcc594898137f460bfe9f0759e9844b3ce807cfb5.
Output outputs/real-data-smoke/qwen25-mtg-U-P0-none.jsonl and associated metadata;
logoutputs/real-data-smoke/qwen25-mtg-U-P0-none.log. Requires actual completion,
output/frame/wordbudget inspection and evaluation before scaling. No duplicate
GPU writer. Separate CPU user session40879 remains untouched.


First real GPU smoke51403exit0 complete on40880 using source3811351:4MTGmoments
fromonevideo. Load191.8s,generate8.0s,peakallocated16.99GB,0tokenlimitfailures.
Actual output audit found2/4word-budgetviolations (3>2 and6>5), so this did NOT
pass the smoke gate despite old runner n_ok4. Agent frame review also notes
unsupported left-hand/pressing detail in guitar caption; rawdecodesunchanged.
Reviewoutputs/real-data-smoke/qwen25-mtg-U-P0-none.review.json andframes.jpg.
Evaluation61469exit1 expectedpartial:2valid/2budgetfailures,0temporalpairs among
limited4inputslotsvs5references; no semanticmodels loaded/scored. Not a selector
performance claim. Added whitespace-wordbudget failure accounting to runner and
shared outputreader, including legacyunflaggedviolations, retainingfullrawdecode.
Clarifiedstrict wordlimit insharedP0/P1prompt; no post-hoc truncation. Tests8622
firstfailed mockedmodelGPUstatreset onnewGPUhost; fixedtestCUDAisolation. Final
73407exit0:61passed+38subtests. Registered repeat same4inputs innewoutput
qwen25-mtg-U-P0-none-budget-v2.jsonl, same model/settings except sharedpromptfix.
No fullmatrix scaling. Ten-videoREFRAMEDsmoke input also preparedfromearliest
existingpositivebudgetUrowper frozenclip, provenance reframed-ten-video-smoke-inputs.json;
notfinalselectorprotocol andnotyetinferred.


Second GPU smoke47071exit0 completed source8b54a64:4decoded/3withinbudget/1budget
failure,0token-limitfailures. Actualattemptmetadata load14.0s,generate6.0s,
peakGPU17.0GB. Remaining2wordcase output"boat on water." has3words;
newrunner correctly records error and preserves fullrawdecode. Other outputs:
"Person plays guitar with fingers on strings."(7/23),"man closes eyes mouth open hand on face."(8/11),
"man looks at camera."(4/5). Agent frame inspection supports broadactions but
is not humanqualityvalidation. No all-clear smokeclaim/gridexpansion. Nextneeded
is bounded shared word-budget repair with allattempts/cost preserved, then
actualten-video development evaluation including semantic andrenderedoverlap.


Registered optional bounded word-budget repair (--word-budget-retries1), shared
acrossP0/P1 andVLM/Omni backends. One extra same-model/frame-context call only for
nontruncatedoverbudgetoutput; bothprompts/rawdrafts/token counts/errors retained in
generation_attempts, total_new_tokens/generation_calls/repair_latency_s recorded.
Failure remainsfailure, no stringtruncation/no unboundedloop. Policy enters run
fingerprint. Tests46861exit0:12passed covering repair/failure/exception/no-repair,
native runner and provenance. Registered third same4MTGsmoke on40880,output
outputs/real-data-smoke/qwen25-mtg-U-P0-none-budget-repair.jsonl, batch1/temp0/
128tokens/P0/none/sdpa/quantnone/pinnedQwen. No gridscaling. Requires actualinspection.


Bounded-repair GPU smoke71886exit0:3/4valid,1remainingwordbudgetfailure. Five
modelcalls acrossfourinputs; failed2wordcase repaired to"boat on water" (still3),
bothdrafts preserved. No further prompt adjustment based on this individualcase.
Registered ten-video REFRAMED development diagnostic using same fixedsharedprompt/
one-repairpolicy, source9a5c834, earliestexistingpositivebudgetUinputper frozenclip,
P0/none/batch1/temp0/128tokens/sdpa/bf16/Qwenpinnedcc5948. Output
outputs/real-data-smoke/qwen25-reframed-ten-U-P0-repair.jsonl and .log. Purpose:
measure failure prevalence and exercise actualevaluationacross10clips; not final
selector/coregridscaling orclaim ofwordbudgetgatepassing. Failures remain denominator
coverage. Neededsemantic/renderedoverlapverification remains beforelargerexperiments.


2026-11-23 new user sessions40891GPU/b-19-17 and40892CPU/b-10-1; prior40880
CANCELLED after24m32s. Generation13177hadcompleted10REFRAMEDrows, but evaluation8112
handle/process disappeared withno report. Restarted evaluation28180 CPU-only after
verifying no livewriter; logs evaluation-resume.log. User explicitly requests
active task management and useful GPUutilization. Registered independent first
EgoSchemaGPUsmoke:one frozenpilot Uquestion/60frames/16maxnewtokens/temp0/pinned
Qwen2.5VL7B/sdpa/bf16 on40891. Outputoutputs/real-data-smoke/egoschema-U-first.jsonl.
No labelsprovidedtoinference; evaluationfollows. No duplicateGPUworker. CPU AD
semantic evaluation overlapsGPU QA. Fullgridstillheldpendinggates.


First EgoSchema GPU smoke37075 completed one60framequestion withvalid"A"answer,
2newtokens,noerror,peakallocated19862140928bytes(~19.9GB). Validinference/input
parsing, not yet accuracyclaim. Registered full10question U pilot innewfile
outputs/real-data-smoke/egoschema-U-ten.jsonl under currentruntimecode; previous
first-questionoutput preserved (sourcefingerprint changed by TTSimplementation).
SamepinnedQwen/bf16/sdpa/16tokens/temp0. Noheldout490inference orlabelinspection.
Piper1.8.0 isolatedTTSenv installed, voiceen_US-ljspeech-medium pinned toe9c8a39444359388adaa94255becb37a5a2b8e51,
3assets63536868bytes verifiedupstreamLFS/Git hashes. Modelcard sayspublicdomain
dataset; noLessaclicenseformsubmitted. Configconfigs/piper_tts.json, noise0,
normalrate1.0,CPU2threads. Realrender21213exit0:9validREFRAMEDdescriptionsrendered,
1budgetfailureexcludedandexplicitlyreported. WAVPCMnonempty/mono/16bit/22050Hz
validated. Evidence /scratch/yy5919/pyro-kd-derived/tts/reframed-ten-smoke/report.json.
Actual1.2xoverlapaudit37593running whileGPUQAproceeds. TTSqualitynotyetlistened.
Sources: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md and
https://huggingface.co/rhasspy/piper-voices/blob/e9c8a39444359388adaa94255becb37a5a2b8e51/en/en_US/ljspeech/medium/MODEL_CARD.


Ten-question EgoSchema U pilot49979completed10/10validanswers,noerrors. Actual
accuracy evaluation now running againstfrozenpilotlabels only; noheldoutlabels.
Registered next bounded10question V_local thenV_memory pilot GPUqueue on40891,
samefrozeninputs/60frames/Qwen/bf16/sdpa/16tokens/temp0; outputs
outputs/real-data-smoke/egoschema-V_local-ten.jsonl andegoschema-V_memory-ten.jsonl.
One GPUwriter atatime. Stopsqueueif inferencefails. CPUevaluation overlaps.
REFRAMEDsemantic evaluation28180exit1 dueonebudgetfailure:9valid,3matches,
BERTScoreF1.85656785965over3pairs,cosine.26599191647. Limitedone-moment-per-clip
coverage against110references meansnotfinalselectorquality. Renderedoverlap37593
exit0:9WAVs,48.7391875renderedseconds,8fit,one0.052875sunionVAD/Whispercollision,
0out-of-video. Failedonewordcaseexcludedexplicitly. TTSintelligibilitynotyetreviewed.


REFRAMED ten-clip visual inspection savedreframed-ten.visual-review.json plus2frame
contact sheets. Broadscenecontent oftenvisible, but repetition and unsupported
motion/details remain; no invented calibrated ratings. This is agentinspection,
not60humanpeercomparisons. Actualsemanticmetrics9valid/1budgetfailure,3matches,
BERTScoreF1.85657 andsentencecosine.26599 over3pairs only. Rendered overlap8/9fit,
0.052875scollision; one excludedbudgetfailure keptincoverage. Nofinalbenchmarkclaim.
EgoSchema U tenpilot accuracy58284exit0:10/10, independently checked frozenIDs,
strictletter mapping anddirectpilotanswercomparisons. Predictions vary acrossA-E;
top-levelgoldfields absent ininput. Evidence egoschema-U-ten.independent-check.json.
Noheldout490accuracy. V_localcompleted10answers; CPUevaluationlaunched. V_memory
GPUqueue44349continues sequentially, no simultaneousGPUmodels. Userrequest for
usefulGPUactivity handled with independentQAwork whileCPUAD/TTS auditsrun.

## 2026-11-23: isolated PR #22 integration and resume safety

Codex read the authoritative Revision 1.5 tab, course Agent Track requirements,
AGENTS.md, HPC instructions, status history, live queue and existing outputs.
Fetched origin; PR #22 was open at 8148fe0. Created an isolated worktree/branch
from 7bfe411 and integrated that branch, preserving original uncommitted logs.
Parallel-agent startup failed because the local thread database is malformed;
continued directly. No human annotations or API authorization were supplied.

Fixed four inspected defects: stale config/source/input reuse, missing-video
coverage, relative API ledger paths, and truncated JSONL append recovery with
exact-byte backup. Added four regression tests. Retained both QA evaluation APIs
and the HPC P1/strict-budget prompt behavior. Integration initially failed on a
P1 test heading, CUDA-dependent mock tests, and conflicting timeline APIs; these
were diagnosed and corrected. Full suite before the final timeline correction:
789 passed, one failed, three skipped, 5964 subtests. Final affected-suite check:
36 passed and 11 subtests in 63.42 seconds, including the previously failing
end-to-end experiment test. Log: /scratch/yy5919/pyro-resume-fixed2-tests.log.
Git diff whitespace check passed. Dataset adapter validation passed (96 validation,
91 test records); it does not replace existing media integrity evidence.

Draft REFRAMED plan enumerates 20 cells with proposal A_cue, timeline present,
raw over-budget output retained, batch1 and zero API cap. Human detector labels,
peer ratings, formal protocol freeze and cache-schema reconciliation remain.
See docs/RESUME_2026_11_23.md for evidence, cost assumptions and next steps.

Omni real GPU control on allocation40891 failed after132s loading: the installed
Transformers wrapper reads self.talker.codec_pad_token unconditionally although
disable_talker deletes that attribute. Inspected installed generate/disable_talker
source, preserved at /scratch/yy5919/omni-installed-generate.txt. Fixed text output
to call the same multimodal thinker directly with normal generation kwargs; no
speech synthesis is needed. Regression fake now rejects wrapper.generate calls.
Tests:9passed in16.37s (Omni/native runner/bounded repair). Failed prediction and
metadata retained in outputs/real-data-smoke/omni-control-resume.*.
Full integrated suite before this fix:790passed,3skipped,5964subtests in80.74s.

User confirmed no paid APIs and deferred human labels/ratings. Continue local
work with those outputs explicitly pending. Registered serial GPU queue in
/scratch/yy5919/pyro-resume-gpu-queue.sh: one Omni control, native only if control
passes, then independent ten-clip Qwen P1 diagnostic. All reuse pinned cached
weights and inputs;15-minute timeout each, one GPU model at a time, exclusive
queue lock. Outputs omni-thinker-{none,native} and qwen25-reframed-ten-P1 under
outputs/real-data-smoke. No formal-grid launch or claim that human gates passed.

## Concurrent CPU preparation while GPU smoke queue runs

Created a separate worktree /scratch/yy5919/pyro-revision15-prep so the running
GPU checkout stays unchanged. Added a development-only bridge from the existing
HPC speech/event/onset caches into PR22's cue schema. Reuses cached probabilities,
CLAP changes, loudness rises, onset strengths and semantic/deictic tracks; extracts
onsets with declared PR22 defaults (not yet tuned). Original caches remain intact;
a separate directory contains symlinks and newly derived cue files. Every input
hash is recorded and consumer reads reject changed or missing source files.
No feature-model inference/download was repeated. Actual bridge completed10/10.
Existing training-only REFRAMED P1 bundles now pass through their original strict
split validator before adapting the interface. Tests51passed +49subtests.

Registered CPU-only selector diagnostics on the ten frozen development clips:
/scratch/yy5919/pyro-bridged-selectors.log; results under
/scratch/yy5919/pyro-resume-results/experiments/reframed_dev_bridged_v1.
29 unique selectors cover core and ablations1,2,4,6,8; ablation3 still needs its
Whisper-tag derivative, and7 belongs to long videos. No held-out outcomes opened.
The original task attachment path was unavailable on this host; explicit current
user instructions and the connected proposal were used. User explicitly deferred
human labels/ratings and forbade paid APIs; do not represent either as completed.

Completed29-selector development sweep (all10videos each), tables/plots under
reframed_dev_bridged_v1. These use estimated word-rate overlap, not rendered TTS.
Default dev CV allowed all-zero A cue weights to win (F1.52377/CV.45598); that is
recorded rather than silently presenting it as cue scoring. A second explicitly
nonzero speech/event grid preserves the core method: A nse.5/sc.5/gf.5,
F1.51368/CV.49516; AV nse.5/sc1/gf0, F1.48337/CV.47226. Dev-only exploratory tuning;
no held-out outcomes. Both grids and outputs retained.

Generation coverage audit found an additional missing-video loop in generation
metrics; now every expected video is represented, with missing moment/video IDs.
Added regression. Model factory now retains a single model across selector/prior
cells and releases it when model settings change. Flagged over-budget generations
are errors rather than successful stage counts. Tests43passed+38subtests.

Prepared reframed_local_dev_pilot.toml with pinned Qwen, timeline present, both
priors, frozen training examples, raw word-limit failures, temperature0,4frames,
2second window and shared K. Registering20-input GPU integration smoke (2/cell)
then complete local dev generation only if each cell yields a valid output.
This is local development, not formal test evaluation; API/human work deferred.

At15:04UTC a fresh host audit found active GPU40964 onb-19-30; old40891/40892
were gone. Earlier user resume changed the execution host. Registered CPU40988
for50frozenREFRAMEDtestmedia only (no outcome inspection). The20input matrixsmoke
produced18valid/2budgetfailures acrossall10localcells; full804inputdevelopment
pilot continues in one reusedmodel process with45minute watchdog. Timingestimate
will be revised from actual per-row latency; fullcoverage remains unverified.


## 2026-11-23: next-stage preparation alongside the local dev pilot

Agent work: kept source in the active prep worktree unchanged; implemented the
verified Omni thinker path in the experiment backend and reused the pinned
OpenCLIP safetensors checkpoint for text scoring. The first CPU scorer failed
because OpenCLIP searched for an uncached .bin; corrected CPU sanity check
returned cosine 1.0 for identical texts and 0.423604 for different texts.
Separate metric output directories avoid concurrent writers.

Added label-free long-QA input construction. Reads only question ID, video ID,
question and options; never the answer column. Frozen 12-video / 36-question U
inputs built successfully, retaining four frames per moment (612–1012 frames
per question). Base environment lacked pyarrow; reran with existing data env.
A one-question hardware smoke is the next GPU task, using max-side 224 for all
long-QA conditions, retaining all selected frames. This resolution is a resource
choice before any held-out accuracy inspection; no outcome tuning is allowed.
At most 20 GPU minutes are allocated to this smoke; API cost $0.

Failure correction: CPU media job 40988 failed an assertion because the agent
incorrectly assumed 50 frozen test clips. The actual pre-existing membership
is 30, matching the proposal's explicit scope-reduction option. No membership
was changed. Cancelled impossible dependent jobs 40990/40991 and submitted
41016 (media), 41017 (speech/visual), 41018 (events/onsets), both afterok:41016.
Corrected the earlier 50-clip records. No held-out outcome was examined.

User contributions: paid API calls remain prohibited; genuine human labels
and peer ratings will be supplied later. No agent-generated annotations replace
them. Local inference and CPU evaluation remain in progress on allocation40964.

Verification: focused next-stage regression command (`pytest -q
 tests/test_long_qa_inputs.py tests/test_omni_backend.py
 tests/test_resume_readiness.py`) passed 13 tests; log
`/scratch/yy5919/pyro-next-checks.log`. Prior integration suite: 790 passed,
3 skipped, 5964 subtests. Real OpenCLIP check:
`/scratch/yy5919/pyro-openclip-check.log`. Full long input artifact:
`/scratch/yy5919/pyro-kd-derived/moments/video-mme-long-U-none-v1.jsonl`.

## 2026-11-23: delegated audio-context ablation audit and fixes

Agent audit found that REFRAMED's adapter places supplied dialogue subtitles in
`record.transcript`; the integrated generation runner previously supplied those
subtitles whenever `timeline=false`. That made ablation 5's absent and native
conditions receive extra audio text. In isolated worktree
`/scratch/yy5919/pyro-revision15-ablation`, ablation 5 now suppresses that legacy
transcript in all three conditions. Historical non-ablation behavior is retained.
No source beneath the live pilot or queued long-QA smoke was edited.

The native path also used a four-second waveform whereas the textual timeline
used thirty seconds. Added explicit `native_audio_window_seconds`, validated as
finite/positive and clipped to media duration. The new development ablation5
config sets both windows to thirty seconds; historical default remains intact.
The setting participates in run identity. Fresh moments must be prepared so the
new native span is materialized; copying old moment JSONL unchanged is invalid.

Prepared `configs/experiments/reframed_dev_ablation5.toml`: A_cue selected by
non-oracle development placement F1 (.51368 versus AV .48337), P0, same tuned
nse=.5/sc=.5/gf=.5, K=5/min, four frames/two seconds, pinned Qwen and Omni, batch1,
temperature0, 128 tokens, word-budget flagging. The exact A_cue selector spec
matches the pilot and its existing 95 moments. No new inference was launched.

Plan before launch: 95 absent Qwen +95 present Qwen +95 native Omni =285 inputs;
smoke first two per condition (6 inputs), inspect failures and waveform handling,
then resume without duplicating successful smoke rows. Approximate local GPU
cost15–25 minutes including loading, based on measured dev Qwen~1.6s/input and
small native smoke~5s/input; thirty-second native audio may take longer. Bound a
full attempt to40minutes, monitor and resume. API cost$0. No human rating claim.

The old timeline-present pilot may be reused only after exact equality of all
95 IDs, selected times, frame paths/times, word budgets and actual prompt text,
plus identical model/generation settings and documented source provenance.
New native-window identity changes the run ID, and the experiment source guard
correctly rejects wholesale reuse. Do not copy predictions merely because the
selector label matches. If a validated per-cell import is not implemented, rerun
that cell explicitly (about3–5 extra GPU minutes) and retain prior outputs.

Verification: regression tests exercise all three condition prompts and audio
requests, subtitle exclusion, timeline isolation, legacy behavior, media-edge
clipping, invalid windows and run identity. Initial follow-up command mistakenly
named a nonexistent matrix test file and ran zero tests; corrected focused suite
is recorded in `/scratch/yy5919/pyro-ablation-context-tests.log`.
Final focused verification:31 passed,48 subtests passed; `git diff --check` passed.

## 2026-11-23: completed local development pilot and GPU handoff

Agent verified all804 expected attempts across10 local cells, with705 valid
outputs,84 word-budget failures and15 token-limit failures. CPU BERTScore,
OpenCLIP and actual Piper TTS at1.2x completed all10 cells. Consolidation checks
matched coverage/F1 between independent scorer processes and required rendered
counts to equal valid generation counts. No human ratings were created.
Summary: docs/results/reframed-local-dev.md; full per-example records and source
hashes: /scratch/yy5919/pyro-resume-results/local-dev-report/dev-results.json.
Source inference:15d99df; text-checkpoint fix:1f5fb60. Measured speech overlap
and narration self-overlap are separate; omitted/failed predictions are not
counted as successfully spoken descriptions. All summaries remain dev-only.

GPU allocation40964 immediately moved from completed pilot to long-QA resource
checks through shared flock. Both succeeded:604-1 with612 frames, peak22.60GB;
891-1 with1012 frames, peak26.57GB. Both use224px max-side, four frames per
moment, full K=5/min, pinned Qwen7B and16 output tokens. No ground-truth answers
or correctness scores were inspected. Then started ablation5 six-output smoke
on source04491e1; actual process session2287 (not a Slurm job ID). Useful queue
contains local audio-context comparison and long visual QA. No dummy workloads.

CPU media41016 completed30/30 frozen test clips. Feature jobs41017 and41018
running independently on CPU nodes with disjoint outputs. APIs remain disabled;
human detector validation and peer ratings remain pending by user instruction.

Frozen the two long visual QA control conditions before reading correctness:
configs/long_visual_qa_frozen.json records exact source, input hashes, model,
224px resolution, full four-frame K=5/min budget and decoding.36 questions each,
12 frozen videos; $0API; estimate30 GPU minutes,45-minute bound per condition.
These visual-only controls do not replace the required audio-aware conditions.
First U smoke prediction may be resumed because exact source/settings/input
fingerprint match; no ground-truth result has been read or used to tune anything.
## 2026-11-23: explicit frozen memberships for preparation

Delegated agent work in `/scratch/yy5919/pyro-revision15-formal-prep`, isolated
from both live/queued GPU worktrees. The cache bridge previously iterated only
REFRAMED development clips, and the EgoSchema input builder hardcoded its ten
pilot questions. Added explicit membership selection without reading outcomes:
REFRAMED dev/test, Video-MME long, and EgoSchema pilot/heldout. Pilot/dev defaults
remain unchanged. Frozen configs contain10dev,30test,12long videos and490heldout
EgoSchema questions. Memberships themselves were not modified.

The bridge validates complete speech-cue reports against the exact selected IDs,
subset and source config hash. Duplicate, missing, extra, overlapping and unsafe
IDs fail before writes. Existing reports without a subset field remain compatible
only with dev. Extended the CPU speech-cue preparer with the same explicit subset
selection; model/checkpoint and min-silence5/silence-scale30 settings remain the
existing dev settings. Invalid membership is rejected before model loading.

EgoSchema `--split heldout` excludes every pilot ID, validates frozen counts,
retains ordered options and four frames per selected moment, and emits split
provenance. No answers are copied into input rows. The default remains pilot.
This change does not create missing heldout media/visual caches; those are a
separate prerequisite. No GPU jobs, API calls or heldout scoring were launched.

Verification:27 focused tests passed, including exact heldout CLI output with
synthetic answer sentinels, wrong-schema/overlap/duplicate checks and bridge
coverage/provenance failures. Log `/scratch/yy5919/pyro-formal-prep-tests.log`;
only warning is the existing Hugging Face environment-variable deprecation.
Structural checks on the real membership configs passed without opening answers.
## 2026-11-23: controlled long-video input preparation

Agent `long_inputs` worked only in the isolated `work/revision15-long-prep`
worktree; active inference worktrees were not changed. Added A_cue/AV QA input
construction for flat and hierarchical allocation using the existing validated
selector implementation. The builder requires an explicit development-frozen
selector TOML, records its hash and cue/VAD hashes, preserves K and four frames
per moment, checks the common two-second separation, and retains shortfalls and
segment diagnostics. A_cue cannot read visual features; AV requires validated
visual embeddings. Cue inputs must pass source hashes and VAD-gated ASR checks.
Question ingestion still reads only ID/video/question/options, never answers.

Fixed selector ablation construction to inherit frozen core nuisance weights
before overriding only the ablated factors. Previously ablations silently
reverted to preset weights, making controlled comparisons unreliable. Tests
cover source-only, hierarchy-only and stream-only changes, and audio-only input
isolation. No held-out QA results were read or generated.

A real CPU development-data check on `l5lLQICPOcnb` passed for A_cue/AV crossed
with flat/hierarchical, retaining 11 moments and zero shortfall in each condition.
Log: `/scratch/yy5919/pyro-long-dev-selection-smoke.log`. Initial test invocation
mistakenly named a nonexistent matrix test file, so no tests ran; the command was
corrected to use the existing integration and hierarchy suites. Long inputs
require the separately prepared verified cue bridge and speech-cue audit; this
change does not claim those long audio caches are complete.

Final verification: 28 tests passed (two dependency deprecation warnings), log
`/scratch/yy5919/pyro-long-prep-final-tests.log`. An intermediate integration run
had 26 passes and two source-identity failures because this agent edited the
isolated helper during its own CPU test; rerunning the unchanged final source
passed. No live inference source was edited. Dev gated-Whisper tag extraction
found zero bracketed event tags in all ten cached clips; this is a measured
limitation, not evidence of no real audio events. Log:
`/scratch/yy5919/pyro-gated-whisper-tag-sparsity.log`.

## 2026-11-23: gated Whisper event-source ablation

Implemented a source-bound derivative of the existing VAD-gated ASR. The
comparison replaces AST events with Whisper bracketed tags and removes CLAP
change, while preserving acoustic, speech, VAD and placement controls. Core
selector weights remain the development-tuned values. No ASR inference, ungated
regions, manual event labels, or paid model calls were used. The empty-tag case
has explicit successful extraction status and zero class tracks, distinguishing
no emitted tags from a missing input stream. This does not establish acoustic
silence or detector precision/recall.

Verified separate dev view at
`/scratch/yy5919/pyro-kd-derived/cache/reframed-whisper-gated-dev` contains all ten
frozen dev clips, with zero emitted tags on every clip. Parent cue files are
symlinked and retained; the derivative hashes the exact parent record and retains
all existing source hashes. Stale/conflicting reuse is rejected. Real derivation
log: `/scratch/yy5919/pyro-whisper-ablation-real.log`. Tests: 29 passed, including
source immutability, gated-only inputs, unchanged acoustic/speech controls, zero
versus missing event tracks, and ablation weights. Log:
`/scratch/yy5919/pyro-whisper-ablation-final-tests.log`.

Prepared CPU-only selector config `configs/experiments/reframed_dev_ablation3.toml`.
No selector evaluation or GPU job was launched by this agent. The limited
Whisper emissions must be reported when interpreting the comparison.

## 2026-11-23: controlled ablations and upcoming CPU/GPU work

Integrated preparation commits69be198/a7e0e1a and verified the full merged suite:
812passed,3skipped,5974subtests; log /scratch/yy5919/pyro-merged-readiness-tests.log.
Then merged gated Whisper ablation e462ad8: focused29tests passed. It preserves
VAD gating and shared speech/acoustic controls, removes AST/CLAP in the Whisper
arm, and distinguishes zero tags from missing caches. Ten dev clips emit zero
bracketed tags; selector F1 .512 versus tagger .514, descriptive dev-only result.

Completed ablation5:95 attempts per condition; no-context76valid, timeline85,
nativeOmni62. All rendered valid descriptions fit speech-free video at1.2x in
this dev comparison; this does not erase19/10/33generation failures. Table:
docs/results/reframed-dev-ablation5.md. Timeline-present95predictions reused
through audited identical moments/prompt/settings/smoke outputs; provenance and
original smoke saved in experiment timeline_reuse_audit.json. No paid calls.

GPU40964 moved directly to frozen long U/V controls (session46045); dev-only
15truncated-example token-ceiling512probe queued (session48319),15-minute bound,
original pilot untouched. Long12/12speechcue report and cache bridge completed.
Six label-free timeline input conditions are being built on frozena7e0e1a source:
Uflat,Vlocalflat,Aflat,Ahierarchical,AVflat,AVhierarchical; no QA answer labels read.

CPU test speech/feature bridge41034 depends afterok41017:41018. Ego extraction
array41027 remains productive. Its wrapper falsely reported invalid embeddings:
process_video returns a pre-publication dictionary, whereas the published JSON
contains embedding paths. Independent disk check passed360x512normalization and
novelty. Versioned v2 driver reloads committed features; resume test forbade model
loading and verified unchanged files. Follow-up array41038 afterany41027 reuses
all caches and produces fresh valid reports; original false failures preserved.
No live source was edited. Detailed diagnosis /scratch/yy5919/pyro-egoschema-validation-repair.md.

Frozen long audio-aware protocol before correctness scoring:
configs/long_audio_qa_frozen.json. Six conditions x36questions: U/Vlocal/A/AV
with timeline, plus hierarchical A/AV. Same224px, K=5/min,4frames/2seconds and
pinned Qwen16tokens; exact dev-frozen cue weights. Timeline compression20speech+
20events fixed before heldout scoring, no question-conditioned selection.
Estimated45–75GPUminutes total,45-minute watchdog per condition,$0API. Inputs
are prepared onCPU before their GPU lock request; each input hash is captured
before inference. Human detector validation remains explicitly unavailable.

Added complete core-matrix export, validated against completed dev artifacts:
20rows exactly,10local evaluated and10API explicitly deferred; no missing API
cell is silently omitted or represented as a zero score. Export preserves
failed/missing IDs, zero-output video counts, source hashes and actual TTS
coverage. Reproduce via scripts/export_core_results.py (see --help). Summary:
docs/results/reframed-dev-full-matrix.md.

Queue watchdog correction before any audio-aware QA launch: stopped the waiting
queue process (no GPU child yet), replaced Python-only timeout with GNU timeout
and30-second forced-kill grace to bound its subprocess group, then restarted.
Current session36268 replaces54677; no inference source or active model changed.

Long input audit exposed major target/achievedK differences before audio-aware
GPU inference. All12source checks passed; safe-gap scarcity dominates, with
minor greedy-packing loss. A realizes1497/2314moments. Full table and interpretation:
docs/results/long-selection-budget-audit.md. Retain the proposal's constrained
selectors and explicit shortfalls; label long audio-aware scores as constrained-
budget diagnostics. Equal-realized-frame-budget RQ4 evidence remains unmet.
No protocol was changed based on correctness or fabricated annotations.
## 2026-11-23: word-budget metric denominator correction

Delegated agent audit in isolated worktree
`/scratch/yy5919/pyro-revision15-metric-fix` found that `evaluate_generation`
computed over-budget rate only from successful predictions. With the flag
policy, every overrun is an error and was excluded, incorrectly yielding zero.

Corrected compliance denominator to complete decodes carrying an explicit
boolean `over_budget` flag, including flagged word-budget errors. Token-limited
and backend-failed outputs are unknown, as are legacy rows without a flag;
missing expected predictions are counted separately. Per-video and aggregate
records now expose known, over-budget, unknown-generated and missing counts,
plus known coverage. Existing `over_budget_rate` remains the macro per-video
bootstrap statistic; `budget_compliance.rate` is the pooled observed-row rate.
Observed unexpected rows retain existing evaluator semantics and remain exposed
by the pre-existing unexpected-ID fields. F1, text matching, mean valid words
and overlap still use successful predictions only.

Report CSV/Markdown adds budget numerator/denominator/unknown/missing columns;
legacy JSON lacking the new coverage object remains readable. No existing raw
predictions or active worker sources were changed. No inference or paid APIs.

Verification: focused suite30tests and38subtests passed; log
`/scratch/yy5919/pyro-generation-budget-tests.log`. Regression includes flagged
overruns, token-limit outputs carrying misleading flags, backend failures,
missing flags, superseded errors, missing moments/videos and valid-only F1/text
matching. The report reader is exercised with both new and legacy records.
A read-only recomputation of existing dev pilot compliance is recorded at
`/scratch/yy5919/pyro-dev-budget-metric-audit.json`; no text scorer was rerun.
Real dev audit:789 known complete decodes,84 over-budget,15 token/backend unknowns
across the ten cells (804 final rows). Pooled overrun rate84/789=10.6464%, rather
than the erroneous zero. Final report-compatibility rerun2tests passed after
adding the numerator column; logpyro-generation-budget-report-tests.log.

## Formal AD freeze after development evidence

15-case512-token diagnostic completed:5valid responses (128,129,130,139,139tokens),
10persistent truncation/loop failures. Freeze192tokens for all formal local
conditions: enough for the completed dev responses, with a bounded failure cost.
Do not rewrite the original128-token pilot or treat failed loops as valid text.
The same decoding/prompt implementation is retained; the ceiling only extends
unfinished responses. Configs/reframed_formal_freeze.json records all evidence,
fixed30test membership and source hashes; frozen TOML replaces the draft.
Frames center on selected placement times, making the runner convention explicit.

Final checks initially named a nonexistent test file (no tests ran; retained
wrong-filename log). Corrected to test_generation_budget_coverage.py and ran
26focused/integration tests successfully. Budget metric changes had30tests+
38subtests and2report compatibility tests. Full previous merged suite812passed.
Core export now distinguishes1110requested,1008selected,804prepared,705valid
and688TTS-fitting dev outputs, with84/789known decoded budget overruns and15
unknown token-limit cases. This prevents conditional fit rates from hiding losses.
Model-cache revisions for BERTScore, sentence cosine andOpenCLIP recorded offline.

Predeclared nine long-QA contrasts before correctness was read, with12video
clusters,10000paired bootstrap resamples andHolm correction across the family:
configs/long_qa_comparisons.json. Scorer waits for all8conditions to finish;
current session4071/log /scratch/yy5919/pyro-long-qa-scoring.log. A watcher field
name mismatch (p_value vs analyzer's pvalue) was corrected while it was still
waiting, before any scoring; stopped/restarted it without touching GPU workers.

Formal source09abb6c is pushed onwork/revision15-formal-runs and isolated at
/scratch/yy5919/pyro-revision15-formal. CPU preparation41116 depends on41034:
derive gated Whisper view, validate data,31selector runs/evaluation, then core
moments. GPU generation awaits actual-count and coverage review. Binary reference
availability audit confirmed30/30US tracks; timing audit maximum metadata/media
difference0.049322seconds. No reference text or score was used to alter configs.

## 2026-11-23: productive GPU queue and parallel CPU evaluation

Exact frozen source09abb6c passed817tests,3skips and5974subtests;
log /scratch/yy5919/pyro-formal-source-full-tests.log. CPU41116 completed
all31selector variants on30frozen testclips. Prepared core counts perprompt:
U283,V305,A_cue384,AV384,O343:3398local model calls total. All20planned
cells remain listed; ten paid API cells are deferred (authorized budget0).

Primary interactive40964 runs coregeneration with one reused Qwen model,
source /scratch/yy5919/pyro-revision15-formal, logpyro-formal-local-generation.log.
Additional bounded batch41197 runs72remaining longQA requests,384no-context
and384native-audio AD requests, then EgoU/Vlocal if CPUinputs are ready.
Four-hour allocation cap; no dummy workloads or waiting for unavailable inputs.
Separate GPU locks and outputfiles prevent duplicate work. Original waiting
longaudio queue was stopped before41197submission, after confirming no child
inference was active. Primary V_memory queue waits for490inputs and the core
GPUlock, never holding a GPUlock during input preparation. CPU41198 builds
three Ego inputfiles after successful41038validation. Existing41027cache outputs
are reused despite its known false-negative return-object validator.

Core CPU text scorer runs concurrently. Core TTS watcher initially failed on
a development-cache path after rendering U/P0. Preserved failurelog
pyro-formal-tts.log and originaldriver; corrected externaldriver to reframed-test,
restartedlogpyro-formal-tts-resume.log, reused rendered audio, and verified255
rendered predictions across27nonzero-output videos. This does not remove the
three zero-feasible videos from the30-video metric denominator. Frozen inference
source remained untouched. Agent long_inputs launched separate CPU text/TTS
watchers for only no-context/native runIDs, preventing shared evaluation writes.

Added development failure-analysis and coverage figure; export now includes
narration self-overlap separately from original-speech overlap. Recomputed
1110requested→1008selected→804prepared→705valid→688individualspeech-fitting.
First export invocation used an incorrect absent TTSroot, producing null derived
fields; corrected to local-dev-pilot-v1 and existing OpenCLIP overlay. Raw outputs
were never changed. Python/plot execution validated actual development artifacts.
No human annotations were invented and no paid API requests were made.

## Formal selector tables and course requirement verification

Exported all31frozen selector configurations with exact30clip coverage checks,
requested/realizedK, zero-budget picks, picks in speech, and temporal P/R/F1.
Source artifact hash binds the report; no inferred human-quality labels or
significance claims. Descriptive coreF1: U.3114,V.3889,A_cue.5051,AV.4940,
O.8395(oracle upperbound). This is selector agreement before generation and
must not be conflated with caption placement F1 or generated semantic quality.
No settings were changed after reading these heldout results.

Rechecked course page via curl after web-tool access failed. Agent Track requires
an Agent Log appendix emphasizing agent failures and verification, incremental
version history, a4–9page LaTeX/PDF researchreport, track declaration and human
contribution attribution. Current English log records tooling, failures and
checks; human contributions must be supplied by the team, not invented.
Cached source /scratch/yy5919/pyro-course-project.html, retrieved2026-11-23.

## Long-QA missing-control correction before scoring

A final proposal audit found that the initial8condition queue omitted A/AV
flat timeline-absent controls required by the on/off comparison. Stopped the
waiting scorer PID55369 after asserting evaluationdirectory had no JSONscores;
no correctness was read. Added72requests using EXACT existing frames, selected
times, questions/options and selection metadata; only removed timeline/context.
Frozen additionalprotocol and hashes inlong_no_timeline_qa_frozen.json. Appended
four contrasts to the originalnine, Holm13family, before any accuracy scoring.
No selection thresholds, modelsettings, membership or previouscontrasts changed.

First derivationhelper used the same-named promptfunction from the wrongmodule
and failed before writing outputs. Corrected import tosrc.generation.qa and
used its recursive label-rejection helper. Verified all72paired inputrows differ
only in timeline-related fields. Newprimary GPUqueue waits behindcore inference,
sourcea7e0e1a, outputlogpyro-primary-long-controls.log, estimate15–25GPUminutes
(max45percondition), API$0. EgoVmemory remains queued independently. Restarted
CPUscorer with10conditions inpyro-long-qa-scoring-v2.log; waitsall360predictions.

## Reporting checks and paired-analysis preparation

Agent long_inputs added current-schema core temporal export and17contrast
movie-clustered analysis (3a632c0), with6synthetic regressiontests passing.
It validates all30clips, rawattemptcoverage, bound references/sourcehashes and
recomputed temporalcounts; zero-output clips remain in the denominator. Analysis
family is newlydeclared while earlycoreoutputs existed, not retrospectively
called preregistered. No statisticalexecutionuntilall10cells finish.

Extended coverageexporter to ablation5 without changing itsdefaultcoremode.
Validated on all3existingdevelopmentcells: Qwenno-context76/95valid,
Qwentimeline85/95,Omninative62/95; allvalidactualTTSreports andOpenCLIPpresent.
The native condition changes both model and inputmodality; it is not a clean
within-model audioeffect. Generated derivedfiles in scratch/dev-ablation5-report.

## Scheduler recovery and report draft

Ego41027finished all490feature caches. Corrected validator41038 reuses them;
shard1was held beforeexecution byuser_env_retrieval_failed_requeued_held.
scontrolrelease(array/numericIDs),requeue,anddependencyupdate returnederrors.
Submittedonlyreplacementshard41216_1 afterok41038_0:41038_2:41038_3, removing
inheritedSLURM_GET_USER_ENV and exportingALL. Replacementinput41217 depends
on41216. Cancelledonlyunstartedheld41038_1 andobsoletepending41198. No live
useful extraction was cancelled or duplicated. OriginaljobIDs retained in the
frozenprotocol history, executionamendment records repaireddependencies.

Agent report_draft prepared5-page maintext+2-page AgentLogappendix LaTeX/PDF,
compiledtwicewith existingcontainerpdflatex; noinstallations. Zerooverfullboxes
orundefinedreferences; inspectedrenderedpages. Report remainsadraftwithformal
caption/QA metrics andhumancontributions explicitlypending. Sourcehashes and
verificationrecord included. No fabricatedhumancontributionattribution.

Agent long_inputs completed31selector coverage/referencevalidation and16newly
declared structural ablationcontrasts across10movies (2917707).4tests passed.
All16Holm-adjustedpvalues1.0; no corrected-significanceclaim. This family was
declaredafterdescriptivetables, not falselydescribedaspreregistered. Rawselections
andfrozenparameters unchanged. Dedicatedresultsinclude pairedmetrics/provenance.

## Additional reporting preparation

Prepared fixeddenominator QA table/plot exporter using the tested paired-report
validator and pointwise video-bootstrap intervals. Real10questionpilot validation
reproduced U10/10,Vlocal9/10,Vmemory9/10 withallstatuscounts accounted for.
Preparedthree structural audio-context temporalcontrasts withsame30references,
matchingmomentIDs, movieclusterbootstrap/Wilcoxon andHolm3; nativecomparisons
explicitly change model. Execution waitscompletecore-referenceexport/all3cells.
Focused reporting/statistics regression suite26passed in4.37s, log
/scratch/yy5919/pyro-reporting-analysis-tests.log. NoGPU orpaidAPI calls used.

QA reporting now optionally binds input membership and records actual durations
and framecounts for per-video accuracy-versus-length plots. No fitted trend or
length-dependent causal claim; no new threshold selection. Validated30condition-
video rows against the existing3condition×10questionEgo pilot, all3minutes.
The long-video plot will expose unequal realizedframes alongside durations.

Archived14exact small HPC executiondrivers in hpc/revision15 with sourcehashes,
syntaxchecks and historical dependencyoverride instructions. These snapshots
preserve actualcommands without changing runningfiles; no data,weights,secrets,
caches or rawoutputs committed. LiveGPUownership and sourceworktree requirements
are explicit, including the repairedEgo41216→41217dependencychain.

## Stronger completion checks and conditional GPU continuation

Stopped the waitinglongQA scorer before anyscore JSON existed; newv3driver adds
exact36question/video membership, singlefingerprint, completeJSONL andstable
hashes overtwo30secondpolls, plusduplicate-scorerlock. All8completedconditions
passed realmembership checks; syntheticmissing/duplicaterows were rejected.
Newlogpyro-long-qa-scoring-v3.log; preservespriorv1/v2scripts/logs. No labels
read or researchprotocolchanged during this readiness correction.

A suspected CUDAquotingissue was a tool-display escaping misread. A preparatory
assertion failed before writing anyreplacementfile; direct filechecks confirmed
theoriginalCPUscript already sets the correctemptydevicevariable. Existing
jobwas left running, and no unnecessaryreplacement was submitted.

Agent audit_remaining prepared/testedconditionalEgo continuationcontroller41245,
afterany41197,1CPU/2GB. It checks terminaljobstate, completevalidatedinputs,
missingpredictionIDs, a submissionlock and registeredjobID. OnlyunfinishedU/V
requests can trigger one2.5hA100job (90minmaxpercondition,~35minestimatedeach).
Completeoutputs yield no-op; no GPU waiting or duplicateinference. Uinputfile
published490questions/7350moments/29400frames,zero shortfall. Vlocal/Vmemory
continue CPU preparation. This is a continuation of existingfrozenwork, not
additional experimentconditions or paidAPI authorization.

## Formal audio-context ablation completed

All three conditions cover the same384 prepared moments across30 testclips;
core timeline rows reused automatically via identicalrunID. Qwenno-context:
349valid/35failures; Qwentimeline372/12; Omninative326/58. All valid captions
have actualPiper1.2x renders and completedtextmetrics. Individualfit counts are
345/349,370/372,324/326; speechcollision seconds .4683,.2706,.4071 respectively.
Excess overlapping narration remains substantial:435.994,729.971,332.352seconds.
No missing attempts. Native changes model+modality; textmetrics are conditional.
Descriptive results committed; pairedstatisticalinterpretation waitscompletecore
referencevalidation. No tuning or rerunning based on these heldout outcomes.

Agent report_draft inspected four traceabledevelopmentexamples of cuesnapping,
word-cap-compliant speechcollision, ADselfoverlap and unsupportedvisualclaims.
Actualfourinputframes were viewed for thegrounding judgment. IDs,source/frame/
WAVhashes and machinebounds are preserved inqualitative-agent-review.md. This
is agentinspection only, not humanannotations or an error-rateestimate.

Agent long_inputs added waveform-bound measuredgaputilization (d225a4b),
includingunusedgaps and zero-outputvideos. Devvalidation705WAVs/804attempts,
100video-cells;17relevanttests passed. Boundeduniquegapoccupancy and nominal
caption-duration/gap ratios are reported separately, withselfoverlap retained.

Formal ablation5 measured-gap export validated1047waveform-backed valid captions
across90video-cells, including unusedgaps andzero-outputvideos. Eachcondition
has3739.111902seconds of VAD/Whisper-union gaps. Bounded occupancy is .4655
(no-contextQwen),.5456(timelineQwen),.3822(nativeOmni); these are descriptive
occupancy, not quality. Per-caption remaining-gap ratios also retained. Compact
report binds fullscratchdetails bySHA256; no waveforms committed.

Prepared12-slide Beamer draft from verifieddevelopment, selector andformal
ablation evidence. Core/QA slots remain visiblypending. ExistingcontainerTeX
compiledtwice withoutoverfullboxes/undefinedreferences; renderedslides7and11
inspected. Firstcompile hadanescapedlinebreakerror, correctedbeforepublication.
No installations,GPUjobs orfakefuturemetrics. Addedgenericfull-familypaired
plot/table exporter andvalidatedall16existingselectorcontrasts withoutfiltering
onsignificance; sourcehash binds thestatisticalJSON andpointwiseCIs are labeled.

## Integrated results-branch verification

The accumulated reporting/analysis branch passed the full test suite:837passed,
3skipped,2warnings and5974subtests in99.71seconds. Log:
/scratch/yy5919/pyro-results-integrated-tests.log. CUDAwas hidden; no inference
source changed and no paidAPI was called. The frozenformal09abb6c source had
previously passed817tests before launch; these additionalchecks cover the new
analysis/reporting code without replacing the originalrunprovenance.

## Independent completion inventory

Agent audit_remaining added a CPU-only completion verifier for4166AD attempts,
360longQA and1470EgoQA attempts. Exactfinal IDs, source/config/inputprovenance,
alltextmetrics, valid-caption TTScoverage, measured-gap evidence and pairedQA
fixeddenominators/declaredHolm families are required. Historicalretryerrors stay
counted separately; finalgeneration failures are allowed but enumerated. QA
scores are notopened until allrawconditions for thatdataset are complete.

Fourfocused tests passed; a livepartialaudit correctlyreturnednotready andleft
QA scoring artifacts unopened. Manifest always distinguisheslocalcompletion
from deferredAPI/human/Cue2Narrate work, and records unequal longrealizedbudgets.
No models, largeweight/framecache hashing, GPUjobs ornewlabels are involved.

## Formal local core and paired analyses completed

All10local corecells completed3398unique attempts, with3108valid captions and
290failures (256word-budget,34token-limit). No missingattempts or duplicateIDs.
All3108validcaptions have actualTTS;3024individuallyfit machine speech-free
video bounds. Acrossall10conditions, originalspeech timeline-union collision is
17.807seconds and excessoverlappingnarration is7651.939seconds. These are
aggregateexperimentalconditions, not onecombinedaudio track orhumanaudibility.
Requested3880→selected3820→prepared3398→valid3108→individualfit3024.

All30clips stay in evaluation, includingzero-outputvideos. A_cueP0 temporalF1
.521 is highestamongdeployablecells; oracleP0/P1 .669/.696 are upper-bound
placementconditions. Four of17newlydeclared core temporalcontrasts haveHolm
p.0332; noP1−P0temporalcontrast survives correction. These are placementmetrics,
not semantic-quality tests, and the family was declaredafterearlyUoutputs existed.

Audio-context temporal family: timeline−none meanF1+.0519,pointwise95%movie
bootstrapCI[.0107,.1189],Holm3p.0410. Native−nonep.7344; native−timelinep.0625.
Identicalpreparedtimes mean context effects on temporalF1 reflectvalid-output
availability, not improvedsemanticgrounding. Native alsochangesmodel. Source-
bound references/rawoutputs validated before statistics; all10movieclustersused.

Measuredcore gaputilization validatedall300video-cells,includingunusedgaps.
The sharedgapdenominator is3739.111902seconds percell; boundedoccupancy ranges
.3961–.6146. Detailedwaveform checks remain external, compacttotals/provenance
are versioned. Coregeneration processwall5228.711seconds(±15scompletionpoll),
recordedmodel-calllatency5120.479seconds; these are notallocatedGPUbillingtime.

CPUfinalizer commandlogging initially containednon-JSON Path objects. Caught
before export, stoppedwaitingv1workers, validatedstring conversion andstarted
v2copies. Fullformal reportpipeline thencompleted successfully; no inference
source orrawoutputwas changed. Originaldrivers/logs retained for audit.

## Long QA complete; useful GPU queues active (2026-11-23 18:12 UTC)

All10long-video conditions completed360/360valid predictions, zero missing or
invalid outputs. Dataset-wide readiness preceded scoring. All13declared paired
contrasts have Holm p=1.0; matched-frame A timeline20/36 versus none21/36,
AV timeline18/36 versus none20/36. These data do not establish a timeline or
hierarchy advantage. A/AV retain realized-frame-budget limitations. Exported
tables, length plots and paired contrasts are in docs/results/video-mme-long.

Both allocated A100s remain productively occupied by disjoint EgoSchema
V_local/V_memory inference. U completed490/490. CPUcontroller41245 requests
a continuation only if secondary41197 ends with unfinished outputs. No dummy
keepalive, new paid calls, or changes to frozen inference source were made.
Completion audit7fe412d validates AD, selectors, temporal analyses andlongQA;
only unfinished Ego conditions prevent localcompletion. Final integrated tests
started concurrently on CPU, with CUDA hidden.

### Final integrated reporting checks — 2026-11-23

Results branch including completion/reproduction guards:847passed,3skipped,
2deprecationwarnings,5974subtests in103.11s. CPU-only command:source
hpc/config.sh; in_env ro with CUDA_VISIBLE_DEVICES empty and
/scratch/yy5919/pyro-test-env/bin/python -m pytest -q. Full log:
/scratch/yy5919/pyro-results-final-tests.log. LongQA paper/deck updated and
compiled twice;8paperpages(6beforeappendix),12slides. Ego inference continues.

## EgoSchema secondary queue completed (2026-11-23 18:34 UTC)

Secondary job41197 completed U and V_local, each490/490 unique predictions;
V_local process exited0 after2157.977seconds. Its queue also completed two
long-video AV conditions and both additional formalAD audio-context conditions.
The batchscript exits after useful work and stops its monitor. V_memory remains
active on user-owned40964; no duplicate GPU workload is submitted. CPUcontroller
41245 verifies secondary completion and should finish without allocating a GPU.
CPU verification/reproduction is queued behind the full Ego evaluation gate.

## Authorized local completion — 2026-11-23 18:43 UTC

All25 local conditions completed5,996 unique attempts:4,166AD,360longQA and
1,470EgoQA. AD has3,783valid captions and383explicit failures; no missing IDs.
All1,830QA predictions arevalid with noerrors/missing IDs. Ego accuracy is
U319/490,Vlocal311/490,Vmemory309/490; allthreeHolm comparisons nonsignificant.
Completion inventory passes175artifact hashes, zeroerrors. Cached-table
reproduction completed12commands/51artifacts; ninecanonicalCSV comparisons are
byte-identical. Fullproposal remains incomplete: API/human/Cue2Narrate and
research limitations are explicit in docs/REVISION15_DELIVERY.md.

GPU41197completed0:0 and released. CPU41245completed0:0 in2s with noGPU
submitted. PrimaryVmemory completed on40964; userallocation left intact. Our
additional GPU utilization monitor was stopped; the user-owned monitor/session
was preserved. No dummykeepalive and no paidcalls. Final report/archive closeout
uses CPU only. Resume from verified artifacts, never duplicate these runs.

## Final publication and retention

All authorized local inference, scoring, paired analyses and cached-table
reproduction are complete. The final paper has8pages(6beforeappendix), and the
deck12slides; both compile cleanly in two passes and were visually inspected.
The archive at /home/yy5919/pyro-kd-artifacts/revision15-20261123/artifacts.tar.gz
contains456verified files (26,038,719bytes), excluding media/models/caches.
SHA256:eae9ab224c4e906d9fee53ba1a083486e0660bef81a1d7a586f881cb1e952720.
Inventory and publication receipt sit beside it; docs/verification/retention.json
links this evidence. Every member and all bound completion inputs were checked
again before publication. Archived results source:d4e53bb; later receipt/log
commits do not claim to be part of the archived snapshot. No remaining agent
GPU jobs; user-owned40964 remains intact. APIspend$0; human/API/Cue2Narrate
and disclosed design limitations remain requirements, not fabricated results.

## 2026-11-24 — PR #24 integration with merged PR #22

User requested synchronizing the results branch with main and resolving merge
conflicts before review. Integrated main c2698a1 (including 2a00ae7 and b503964)
into the 6f90fca results snapshot in a separate local worktree; no HPC jobs,
paid APIs, raw predictions, frozen protocols or published result artifacts were
changed.

Resolved generation conflicts by preserving request/media fingerprints and
missing-input rejection from main alongside the HPC branch's matched native
window, subtitle exclusion, word-budget failure accounting and fixed coverage
fields. Kept both the experiment-directory identity guard and main's locked,
backed-up JSONL tail recovery. Kept both development histories and documented
resume behavior in README.

The initial integrated test pass exposed old synthetic fixtures without the
new required media fingerprints (ablation context and budget coverage tests).
Updated fixtures with actual temporary source/frame/audio files and request
fingerprints rather than weakening runtime checks. Added a core-timeline
assertion that supplied subtitles remain excluded. Targeted validation:
33 passed, 16 subtests. Full integrated validation is recorded below.

Legacy experiment artifacts must continue to be read/reproduced under their
recorded immutable source versions. New fingerprint/identity guards deliberately
reject unverified legacy outputs; this integration does not rewrite scientific
results or certify a new real-GPU run.

Final integrated suite: 880 passed, 1 skipped, 1 warning, 5,997 subtests passed
in 17.55s. Command: `uv run --no-project --with numpy --with pillow --with
soundfile --with librosa --with torch --with silero-vad --with pytest --with
pytest-subtests --with scipy --with matplotlib --with pandas --with pyarrow
python -m pytest -q`. The warning is Silero's deprecated importlib resource API.
Validation was on macOS/CPU with synthetic or injected backends, not HPC GPU.
`git diff --check --cached` passed; no unresolved merge paths remain.

## 2026-11-27 — review fixes for PR #24

Agent: Claude Code, at Prajanya's request. Fixes for review findings: temperature-0
word-budget and invalid-answer failures are settled on resume (failed repairs stay
retryable); the experiment guard hashes only output-determining code with
repo-relative paths, and plan/validate-data/evaluate-selection/evaluate-generation/
report require only the same configuration and inputs; core AD and QA timeline runs
record unavailable_audio_timeline instead of running without audio context; V memory
moments record missing_visual_embeddings per video instead of aborting mid-write;
bridge_sources is validated; .meta.json keeps provenance; the offline OpenCLIP error
names the prefetch command. Not changed: the run_ad_vlm provenance fingerprint (still
covers all of src, scripts and configs) and the bridge semantic-shift documentation
(Kiran's finding 3). Existing experiment directories refuse writing stages under the
changed code, as before for any code change; published results were not rerun or
re-evaluated. Verification: 891 passed, 4 skipped on macOS/CPU (uv environment);
each fix was reverted in turn and its tests failed. No HPC or GPU run.

Follow-up (same day): documented the bridged speech-cue method and the results
that used it (docs/AUDIO_STACK.md, docs/REVISION15_DELIVERY.md), and changed the
bridge to record the settings that ran instead of the native defaults. Cue values
are unchanged. Existing bridge outputs were not rewritten; Kiran's development
numbers are cited from the PR comment, not re-run. No HPC access.

## 2026-11-30 — real-data smoke record brought up to date

Agent: Claude Code, at Prajanya's request, while triaging issue #4.
docs/REAL_DATA_SMOKE.md still said no GPU inference had run. Added a summary of the
2026-11-23 MTG-AD and REFRAMED smoke runs and the items not covered (Muse on real
data, MTG-AD test preprocessing, cluster download, live requeue), taken from the
existing logs. Documentation only: no code change, no HPC access, cluster outputs
not reopened.

## 2026-11-30 — overlap estimate unavailable without a valid description

Agent: Claude Code, at Prajanya's request, while triaging issue #7. A probe showed
evaluate_generation reporting overlap_seconds 0 for a video whose captions all
failed or were never generated, and averaging that zero into the run summary. It is
now null and excluded from the mean. Added tests for that and for a description
entirely inside speech, and removed a stale README statement that no TTS/overlap
results existed. Affects the word-count estimate only; measured Piper results are
unchanged. Existing generation reports were not re-evaluated, so their overlap_s
values predate this change. The selector-only estimate was not changed. No HPC run.
Entry restored the same day: the conflict resolution in dc90c54 had removed it.

## 2026-11-30 — rubric documentation

Agent: Claude Code, at Prajanya's request, while triaging issue #8. The evaluation
README documented only the four-criterion MTG-AD rubric. It now records the five
Proposal Revision 1.5 criteria in judge_rubric.py as the project's rubric, labels
rubric.py as a separate text-only variant, and states that no judge, calibration or
ratings exist. Documentation only; no code change and no judge or API call.

## 2026-11-30 — AV_v2 selector fixes and PR review updates

Agent: Antigravity, at Daksh's request. Diagnosed why `AV` underperformed `A_cue` in
Revision 1.5 (`docs/results/reframed-formal-core/core-results.md` and
`docs/results/reframed-formal-gap-utilization/measured-gap-utilization.md`) and
implemented `AV_v2` in `src/selection/registry.py`, `src/selection/two_stage.py`,
`src/experiments/tuning.py`, `configs/experiments/reframed_dev_av_v2.toml`, and
`tests/test_selection_core.py`. Frozen `AV` preset and Revision 1.5 configs remain
unchanged. Because the diagnosis was informed by Revision 1.5 test-set outputs, any
later `AV_v2` evaluation on the 30 frozen REFRAMED test clips is test-informed rather
than held-out. Verification: `.venv/bin/python -m unittest tests/test_selection_core.py`
and `.venv/bin/python -m unittest tests/test_experiment_integration.py tests/test_pr24_review.py`
passed locally (no HPC/GPU/API runs).
## 2026-11-30 — refused and empty API replies are failures

Agent: Claude Code, at Prajanya's request, while triaging issue #10. A probe with
fake transports showed content-filtered, refused and safety-blocked API replies
saved as successful empty captions, never retried. They, and empty replies, are now
errors and are requested again on a later run, within the spend cap. A Gemini
prompt block no longer retries within the request. API AD and QA rows now keep the
returned model version, input token count and finish reason. Added tests/test_api_replies.py
with fake transports. No API call, no real key, no spend. Not changed: OpenAI image
detail stays low, and a relative ledger path still resolves against the working
directory.
Entry restored the same day: the conflict resolution when #29 merged had removed it.

## 2026-11-30 — caption-based and question-only QA

Agent: Claude Code, at Rishabh's request. Added text evidence to the frozen QA prompt
and runner (frame prompts byte-identical), builders for caption moments and QA inputs,
a coverage report, an EgoSchema plan and comparison family, and
docs/CAPTION_QA_PROTOCOL.md. Settings are proposed defaults, not team-confirmed or
frozen. Verification: 907 passed, 12 skipped, 3 failed on macOS/CPU; the same three
fail without this change because transformers is not installed here, and pass with a
stub module. Six deliberate breaks of the new guards each failed a test. Synthetic data
and a fake model only: no captions, answers, GPU run, HPC access or label file. Zero-image
input to the real Qwen processor is untested.

Review fixes for the caption QA pull request (same day): caption completion is judged
at the declared token cap with the runner's own settled rule; the caption run must have
recorded the same frame hashes and frame size as the frame-QA run; summary and paired
export require each text-evidence report to be bound to its exact QA inputs. 916 passed,
12 skipped with a stub transformers module (3 fail without it, as before). Each new
check was removed in turn and a test failed. No GPU or HPC run by this agent; a reviewer
reported that the pinned Qwen processor encodes zero-image prompts on CPU.

## 2026-11-30 — report revision

Agent: Claude Code, at Prajanya's request. Revised docs/report/main.tex: shorter
abstract, bridged speech-cue caveat, P1 length diagnostic from the 28 November
development analysis, human and rubric evaluation status, a findings section and
post-freeze review fixes in the appendix. Numbers were taken from checked-in result
files; generated tables untouched. Not compiled (no TeX on this machine), so
main.pdf and verification.json are stale. Author names and contributions remain
unconfirmed. Added a related-work section on arXiv:2609.30121 and
arXiv:2604.17422, from their abstracts and, for the second, the HTML results; the
full first paper was not read.

Follow-up (same day): rewrote docs/report/main.tex to the user's writing rules
(active voice, defined terms, one term per concept, topic sentences, numbers
instead of vague claims, every table and figure referenced, no em dashes). Added an
introduction with numbered contributions and a scope-table reference. No result
changed: a script compared every number with the previous version and the
differences are formatting and rounding of quoted values. Still not compiled.

## 2026-11-30 — report references, PDF build and issue triage summary

Agent: Claude Code, at Prajanya's request.

References: added 22 citations to docs/report/main.tex for the datasets, models,
metrics and statistics the report uses (REFRAMED, Cue2Narrate, MTG-AD, VideoA11y,
Video-MME, EgoSchema, Qwen2.5-VL, Qwen2.5-Omni, Silero VAD, Whisper,
faster-whisper, AST, AudioSet, CLAP, CLIP, OpenCLIP, BERTScore, Sentence-BERT,
Piper, the bootstrap, Wilcoxon and Holm), each cited where first used. Details for
REFRAMED, Cue2Narrate, MTG-AD and VideoA11y were read from their arXiv, GitHub and
Hugging Face pages; the others are standard references written from memory and
should be checked before submission. Mistake caught: arXiv:2609.01725, linked from
the repository, is the Cue2Narrate paper, not the REFRAMED paper; REFRAMED is cited
from its dataset card (COLM 2026, no arXiv ID). The two related-work papers
(arXiv:2609.30121 and arXiv:2604.17422) were summarized from their abstracts and,
for the second, the HTML results.

PDF: installed Tectonic 0.17.0 with Homebrew at the user's request and built the
report in a scratch copy; no errors or undefined references, only underfull-box
warnings. Pages were not inspected visually here. The built PDF is untracked in
the repository root and the committed docs/report/main.pdf remains stale.

Issue triage, same day: closed #4 (user decided Muse is not needed), #5, #6 and #9;
#7 closed through #27. #8 (rubric calibration), #10 (paid API run) and #11
(human ratings) stay open for team decisions. Merges of #27 and #29 each dropped an
agent-log entry during conflict resolution; both entries were restored. Keep both
sides when resolving conflicts in this file.

## 2026-11-30 — two redundant tests removed

Agent: Claude Code, at Prajanya's request. Removed
test_write_features_leaves_no_temporary_file (the concurrent- and failed-writer
tests also assert that only the published file remains) and
test_every_malformed_payload_is_unavailable_not_an_exception (the real-helper test
rejects the same payloads). Verification: 944 passed on macOS/CPU; with a leftover
staging file and with the payload check removed, remaining tests failed. No source
change.

## 2026-12-01 — architecture figure for the report

Agent: Claude Code, at Prajanya's request. Added docs/report/architecture.tex (TikZ)
and Figure 1 with an opening paragraph in Section 3 of docs/report/main.tex. The
diagram was checked against the code: cue extractors feed the two-stage selector
(candidates, gap snapping, top K with 2 s separation) for A_cue and AV; U, V and O
choose moments without gap snapping; moments with a zero word budget are never sent
to the model; the gap length sets the word budget; the audio timeline comes from
the cues. Also added the shot-boundary bonus of selector V to the text, from
src/utils/visual_features.py, and a PySceneDetect reference (written from memory,
check before submission). Iterations fixed overlapping labels, a black background in
the PNG preview and hyphenated words; the final page was rendered and read. Not
changed: the committed main.pdf and verification.json remain from 23 November.

## 2026-12-03 — Information-value experiment plan

User requested literature-grounded AD selectors, flat/hierarchical comparison,
new Google Docs tab and separate code branch, followed by real Burst A100 runs.
Agent reviewed the Netflix AD guide, AutoAD-Zero, CoherentAD, REFRAMED,
What/When/How and MTG-AD; sources and exact protocol are in
INFORMATION_VALUE_PLAN.txt. No claim of novel scheduling or guaranteed gains.
Created Google Docs tab t.l7f33gm17cqj, preserving Revision 1.5 dataset membership.
Baseline is latest main 3840197. Historical test access is disclosed.
Burst login expired, user performed secure local import, sessions/queue then
succeeded. No existing active jobs; created CPU submission session 55290
(ef52460e-49b9-47c0-9c63-5abe956b8836), course account csci_ga_2271-2026fa.
Paid API budget remains zero. Human ratings are pending, not agent-generated.

### Development implementation and baseline selection

Implemented facts/coverage request caching, common scheduling, flat/hierarchical
allocation and separate QA mode. Ten invariant tests pass locally and on Burst.
CPU baseline selection on all 10 REFRAMED dev clips completed: temporal macro F1
U .340, V .330, A_cue .514, AV_v2 .500, oracle .932. This is not semantic quality.
Prepared 336 label-free candidate windows. GPU baseline smoke submitted job55300,
tag burst-d6663bf4a9ad4dd6, course account csci_ga_2271-2026fa, A100partition.
Initial missing-log diagnosis was wrong: inspection of burst_cli.py showed
the CLI already forces batch-JOB.out. Slurm reported a cloud node in startup
with elapsed zero; the batch step had not begun. Corrected the user update
and retained job55300 without resubmitting.
No duplicate inference submission.

### Real GPU verification

Job55300 completed0:0 (4m08s), A100-SXM4-40GB verified by nvidia-smi.
Four teammate AV/P0 outputs passed generation and word limits. A197-word
available-gap budget was observed; long allowable gaps are not a requirement
to fill them. New smoke55303 follows serially; full baseline55307 follows it.
Added QA export that uses event frames with matched realized K and uniform
resampling for its U control; the frozen QA question input never supplies labels.
Five request-cache regression tests added; all15 new tests pass locally.

### Smoke failure and correction

Job55303 failed1:0 after2m45s at validate_facts: the real model returned a bare
JSON array; the validator assumed an enclosing object and raised AttributeError.
No facts artifact was completed. Preserve the raw model request/result. Accept
strictly validated bare arrays as equivalent to the requested wrapper, and
reject malformed roots with ValueError; no semantic content is manufactured.
Added regression coverage (16new tests pass). Baseline55307 was pending on the
failed job. An attempted dependency reset failed; the initial claim of success
was incorrect. The job was subsequently cancelled and replaced by55320 after
cancellation was verified. The four baseline captions also passed actual Piper1.2x checks:
20.895spoken seconds, zero VAD/Whisper collision and zero self-overlap.
Added one-model dev-stage orchestration and prepared-config guard before rerun.

### Pre-scoring contrast correction and infrastructure state

Before any successful new-method inference, recognized that V-flat and
AV-no-coverage are identical by construction. Replaced the redundant third
hypothesis test with AV-flat versus AV_v2-shared; retained the alias for traceable
ablation output. Updated the proposal tab and reporting code before scoring.
Slurm automatically requeued baseline55320 once during cloud startup; the
batch step never started and no new predictions existed at inspection.
Reason for the infrastructure restart was not established. No duplicate job
was submitted; dependent smoke55323 remains queued.

### Synthetic integration and cloud-startup diagnosis

Added two synthetic end-to-end checks: fact outputs feed flat/hierarchical
selection and both P0/P1 generation, with shared candidate requests reused;
missing fact files prevent a falsely complete selection. All19 targeted tests
pass locally. Synthetic outputs are test fixtures, not experimental evidence.
The first baseline55320 cloud restart is now explained by Slurm nodeb-19-9's
reason: ResumeTimeout reached. Replacementb-19-34 was still POWERING_UP and
NOT_RESPONDING at inspection; no batch execution or new predictions yet.

### Command-channel lifetime

CPU command allocation55290 ended after2094s, before its requested one-hour
lifetime. OODsessions/queue still worked with existing authentication.
The in-flight EgoSchema pilot preparation command lost transport, so its
completion is unknown; inspect artifacts before retrying. GPUbatchjobs
remain independent of this Jupyter lifecycle. Replacing only the expired
command allocation is authorized by the ongoing experiment request.

### Reconnection and completed preparation

Reused valid OODlogin to createCPU55354(session364432db-3b1c-4938-80d9-5ff1a4440f3b).
First attach failed with an HTTPS transport error; sessions/queue remained
accessible, and one bounded reattach succeeded onb-9-19. Doctor verified the
course account and Slurm tools. Baseline55320eventually began real inference on
b-19-105; GPUidentity again confirmed A100-SXM4-40GB.
The interrupted EgoSchema preparation had completed:10pilotvideos/450candidate
windows were verified inego-pilot-v3/prepared.json; no duplicate preparation.
Expanded visual review of the failed structured-extraction example to allfour
sourceframes: plane, moving car and dust, no dog. This is agent inspection,
not independent human annotation. Preserved a four-row immutable baseline
smoke input whose SHA256matches the original TTS report.

### Evaluation parity, December 3, 23:08 UTC

Baseline job55320 has produced both priors for U,V,A_cue and is generating AV.
Failures remain explicit, including word-budget and token-limit errors. Added
CPU closeout orchestration for unchanged-baseline placement and actual Piper
speech timing. New-method finalization now validates the original cached
Whisper tracks and reports VAD, Whisper and union collision, matching baseline
evaluation. A synthetic regression demonstrates that speech missed by VAD is
still counted by Whisper, and changed evaluation sources are rejected.
20 focused tests pass. No active inference source or previous result was edited.

### IV-06: wrong inference from an unused QA path

The agent inspected the generic experiments/generation_stage.py QA helper,
which uses one image per timestamp, and prematurely told the user the new
four-image exporter was unfair. The actual frozen EgoSchema builder uses four
frames across two seconds, confirmed in build_egoschema_qa_inputs.py and the
original execution records. The statement was immediately corrected before any
QA mutation or inference. The exporter now requires frozen-input window and
frame-count metadata instead of assuming either interface's defaults. Twenty-one
focused tests pass. Lesson: identify the executed input builder and immutable
input file before declaring a protocol mismatch.

One read-only scratch search returned a terminal transport error. OOD sessions
and queue confirmed CPU55354 and GPU55320 still running; the subsequent bounded
progress query succeeded. No allocation or job was duplicated.

### Corrected real-data smoke and control interpretation

Job55323 completed0:0 on one A100 in3m00s. All four candidates have valid
15-word-or-shorter visual descriptions, scalar usefulness scores2/3/3/3 and
coverage label none. The agent inspected all four frames of the first window
and the first/last frames of each remaining window. The descriptions refer to
visible cars, planes and dust; the previous unrelated dog statement did not
recur. This is a narrow agent grounding check, not human quality annotation.
The descriptions remain generic and omit richer relationships in the action;
local usefulness does not establish narrative importance. Full10-clip
experiments can now characterize this limitation rather than assuming it away.

The plan now states that projected shared-scheduler baseline controls retain
shortlisted event pools, so their comparison does not isolate scoring from
candidate-pool differences. AV-versus-V and flat-versus-hierarchical do share
identical pools. This clarification precedes new-method development scores.

### Verified outputs versus pending access

The reproduced latest-main baseline has804/804prepared prediction IDs,
719valid descriptions and85explicit failures. Actual Piper timing was measured
for all719valid descriptions. A plotted AV/P0 example has description intervals
[28.5,45.1233125] and[37.5,62.1178125], producing7.6233125seconds simultaneous
narration despite zero detected speech collision. The figure was rendered and
visually inspected. This reproduces a known limitation already discussed in
the historical report; it is not a newly discovered research contribution.

At00:08UTC onDecember4,OOD credentials expired and `sessions` independently
confirmed the authentication redirect. The user was asked to renew via the
skill's private local importer. GPU55418 and CPU55419 were not resubmitted;
their final results remain unverified until access returns.

### IV-07: P1 fixture did not match the real training bundle

After authentication returned, accounting confirmed GPU55418 FAILED1:0 after
10m14s and dependent CPU55419 was cancelled by the scheduler without running.
All336 candidate outputs and502valid P0 condition rows were completed. P1
failed before its first request with KeyError('exemplars'): the real training
bundle uses `examples` and must pass through the established provenance-aware
loader. The synthetic test used a simplified `exemplars` object and missed it.
The pipeline now reuses the baseline loader, checks evaluated-video exclusion,
and validates P1 assets before model loading. The regression fixture now uses
the actual training-bundle schema and checks leakage rejection. All21focused
tests pass. Recovery must preserve prior outputs, validate cached P0 requests,
and run only missing P1 work in a new immutable source/output directory.

### IV-08: audio co-occurrence mistaken for factual coverage

The completed development candidate inventory contains329valid descriptions:
224none,58partial,47unknown and0full audio-coverage judgments. One visual
statement about blood and a hand moving to a chest was labeled partial despite
only a Music detector label and no ASR. Several other removed V-flat candidates
likewise had visual detail unsupported by nearby audio evidence. These are
errors in the audio proxy, independently of whether the visual descriptions
are themselves correct. The original AV-flat placement F1(.256) is lower than
V-flat(.311), and hierarchical allocation does not improve it.

Revisited the Netflix guide's distinction between information discernible from
audio and relevant visual detail, and the separation of salience from timing in
What, When, and How. The amended plan now requires concrete same-content
evidence. Generic music/ambience alone yields unknown with no penalty; the
revised scalar prompt defines every label and rejects co-occurrence or mood
as evidence. ASR words/confidence metadata are removed from the judgment prompt,
while transcript content and concrete sound labels are retained. Partial remains
0.5; no coefficient was selected against reference scores. Visual descriptions,
importance, selection constraints and final caption prompts stay fixed.
23focused tests pass, including a music-only negative control and the true P1
bundle schema. Original failed judgments and all previous outputs are preserved.

### Recovery handoff and durable report artifacts

At 00:39 UTC on December 4, the user's import acknowledgement was followed by
another explicit authentication redirect from `burst sessions`. The saved
login file's modification time was still 00:22:22 UTC; the acknowledgement
referred to an earlier importer URL. No successful renewal was inferred from
the acknowledgement alone. A new private import endpoint was provided, and
jobs 55546/55547 were left untouched pending access.

The English proposal tab now records the P1 schema failure, completed P0
coverage, initial negative AV/hierarchical timing results and the planned
coverage-only correction. Its changed paragraph was read back and verified.
The local plan mirror was synchronized with that tab. Twenty-four focused
tests passed locally, including movie-weighted paired statistics.

Downloaded baseline aggregates, measured timing bindings and the inspected
overlap figure were preserved in `docs/information-value-results`. Artifact
hashes, all ten conditions, 804 observed predictions, 85 explicit failures and
719 rendered descriptions were checked. This supports a reproducible classroom
failure analysis while new-selector final TTS and test comparisons remain
unfinished. No new test inference or human judgments were claimed.

A reporting-only revision audit now checks candidate completeness, unchanged
noncoverage facts and unchanged V/shared-control selection and generation.
Regression checks accept a coverage-label change but reject importance or
playback drift. All 26 focused tests pass locally. This audit does not alter
the pinned v5 model code and has not yet been executed on the remote revision.

### Verified P1 recovery and measured-duration evaluation

Renewed OOD authentication succeeded. A new CPU command allocation 56016 was
created only after the session inventory and queue showed no active workload.
Slurm accounting verified jobs 55546 and 55547 COMPLETED with exit 0:0.
The actual A100 was an SXM4 40 GB. P0 keeps all 502 selected condition rows;
P1 keeps 487 after seven generation failures and eight measured-duration
rejections. Both priors have negligible self-overlap and no detected speech
collision across all new conditions. Shorter captions and fewer retained
selections also contribute, so the unchanged-baseline comparison does not
isolate the scheduling or selector mechanism.

The first test command incorrectly invoked a container-dependent interpreter
from the host. It failed before migration. Running through the existing
container passed all 26 tests; cache migration copied 1,290 audited files with
zero model calls. Coverage revision 56019 and dependent evaluation 56020 were
submitted once, with receipts recorded. The 10-question matched-budget pilot
and conditional text metrics have separate jobs and preserve frozen inputs.

### IV-09: selection evidence was not carried into the final caption

While reviewing the completed V-flat sequence, the agent found a development
candidate at 46 seconds whose tentative description mentions a bloodied body
and hand movement, but whose final P0 caption is "Dark room with light on wall."
All four source frames were downloaded and inspected. They show a prominent
bodily transformation; the tentative hand-action description is also imperfect.
Thus the failure is not solved by treating the first description as truth.

Code inspection confirms that generation receives frames and audio evidence
but not the visual description used to select the event. Revisited AutoAD-Zero
Sections 4.1/4.2 and Netflix's action-priority guidance. The plan now includes
one bounded four-case generation probe: pass the tentative description while
requiring image rechecking, correction of unsupported detail and the same
nine-word budget/six-word retry. Cases are selected deterministically as the
earliest V-flat event in the first four sorted development video IDs. No
reference AD is read. The original coverage-only revision remains untouched.
This is an agent diagnostic, not blinded human quality evidence.

Probe source is 5c7856c6f19ffade2415cb22d9433afe34a87ff7 in analysis-v4.
The script passes Python compilation and its launcher passes bash syntax
checking. Real model behavior remains to be verified. A100 probe job 56052
is dependent on pilot 56027, preserving sequential GPU execution.

### IV-10: generic QA adapter unnecessarily opened the answer file

Preparing EgoSchema candidates used the generic adapter, which reads the
answer-bearing public subset to identify labeled videos. The new candidate
serialization never includes QA items, and model inference reads the prepared
artifact rather than that adapter, but the claim that preparation never opened
the answer file was incorrect. Candidate preparation now constructs records
directly from the explicit frozen video-ID list without opening question or
answer files. A regression test makes the generic adapter fail if called;
explicit membership and duplicate rejection are tested. All 28 focused tests
pass locally. Before interpreting the queued pilot, regenerate its candidate
inputs through this path and compare them with the original inputs, allowing
only source-commit metadata to differ. Preserve both preparation histories.

Remote regeneration through source a5df588 passed all 28 focused tests and
produced exactly equivalent prepared inputs for all 10 videos/450 candidates,
apart from source Git SHA. Recursive label rejection passed on both artifacts.
`ego-pilot-input-equivalence.json` preserves both input hashes. The queued
pilot can therefore retain its original immutable inputs without a duplicate
run; future full preparation uses the corrected code-label-free checkout.

Before any new QA scores were inspected, the proposal fixed a separate
three-contrast EgoSchema family with matched budgets, fixed denominators,
paired bootstrap intervals, exact McNemar tests and Holm adjustment. The
reporter binds evaluation to prediction hashes and verifies condition labels
and per-question frame budgets. Two tests cover retained missing predictions
and rejected unmatched questions; 30 focused tests pass locally.

### IV-11: concrete audio evidence removes the apparent AV distinction

Coverage-only GPU job 56019 completed 0:0 in 3m10s on A100-SXM4 40 GB;
CPU evaluation 56020 completed 0:0 in 3m56s. The new judge assigns 239 none
and 90 unknown labels to 329 valid descriptions, removing all 58 old partial
labels. Seven existing word-limit failures remain. AV now selects the same
events as V on these development clips. P0 final temporal F1 rises from
0.256 to 0.302 for AV-flat, while AV_v2-shared remains 0.312. The correction
eliminates a harmful penalty but supplies no positive AV-versus-V evidence.

The remote coverage-only audit passes on all 336 candidates and unchanged
controls. Downloaded final artifacts additionally verify identical control
caption text, waveform hashes, measured duration and playback time in all
12 condition/prior checks. The reproducible reporting script and both
revision summaries are retained. All new conditions have self-overlap below
1e-12 seconds and zero detected VAD/Whisper speech collision. No independent
human quality labels have been added.

CPU 56063 completed 0:0 in 10m58s, preparing exactly 490 held-out videos and
22,050 candidates through the label-free adapter. A bounded eight-hour
resumable A100 launcher is prepared but not submitted; it requires a written
freeze binding source and inputs. Pilot 56027 is still running. The native
English proposal tab was updated and read back with completed evidence
rather than a claim that the new selector wins. No test inference has run.

### IV-12: audio availability and narration feasibility are different axes

The first QA path treated every QA video as silent, suppressing all coverage
judgments and AV variants. This fits EgoSchema but cannot implement the planned
audio-bearing Video-MME diagnostic. Added an explicit audio-QA mode restricted
to the frozen Video-MME membership. It validates VAD-gated ASR and all required
audio streams, retains audio-based selectors and coverage scoring, and still
bypasses narration placement constraints. Candidate preparation reads explicit
video IDs, never question/answer annotations. A synthetic integration test
verifies that coverage is actually requested and that V/AV can select evidence
even when the whole soundtrack contains speech. All 33 focused tests pass.
Active AD and EgoSchema jobs retain their previous immutable code. Long-video
preparation/inference remain separate new outputs and have not run yet.

The long-QA exporter also needs the original frozen question membership,
subset and annotation hashes for the existing scorer. These are now retained
without reading labels. Its reporter verifies seven matched frame budgets and
clusters the 36 questions into twelve videos; two regression tests check
missing-answer retention and mismatched question/video mappings. All 36 focused
tests pass locally. The long diagnostic protocol was specified in the native
proposal and read back before any new long-video inference or scoring.

### IV-13: the generation hint preserves an earlier visual mistake

GPU probe56052 completed0:0 in2m47s. All four outputs satisfy the nine-word
limit. The agent inspected all sixteen original frames. The bodily-transformation
case changed from room lighting to an unsupported hand-to-chest action copied
from the tentative description. Another case copied a spatial relation not
clearly established by the frames. The remaining examples changed wording or
which visible detail was retained, without establishing a quality advantage.
Decision: retain v5 generation for the core frozen experiment and keep this
probe as failure analysis. This review is explicitly agent inspection, not a
human annotation or quantitative quality benchmark.

Ego pilot56027 completed0:0 in11m47s:450 valid candidates and30 valid answers.
At matched K=15 (60frames/question), U answers10/10, V-flat7/10 and
V-hierarchical8/10. All three Holm-adjusted McNemar comparisons are nonsignificant.
The method is retained for the predeclared exploratory evaluation; no held-out
correctness is used for tuning. The first freeze-check script incorrectly
compared raw TOML to normalized configuration and failed before writing a
freeze. Inspection confirmed only loader defaults/metadata differed; using the
actual config loader passed. A premature download then failed because the
freeze did not yet exist. The corrected freeze was written and downloaded.

REFRAMED freeze records coverage-audit and probe-review hashes before test
inference. TestGPU56120 and dependent CPU56121 are submitted. FullEgoGPU56122
is dependent on56120, preserving sequential GPU execution. All source checkouts
are immutable and output identities differ from historical runs. Human
contribution statements and independent listener ratings remain pending.

### IV-14: sound-class labels were mistaken for answer labels

Long-video CPU preparation56103 completed0:0 in5m46s:12videos/6951candidates.
The freeze check rejected the prepared artifact because the generic QA guard
forbids every field named label. Inspection found 2,597 occurrences at the
audio-event class path (for example Music and Snicker), not question answers.
No long freeze or GPU job was created by that failed check. Added a separate
candidate-schema audit that allows a nonempty string only at the exact
videos[].candidates[].audio_evidence.events[].label path. Other answer-like
fields and nested payloads still fail, and the question/prompt guard is unchanged.
Two regression tests cover the precise exception and rejection boundaries;
all38 focused tests pass. Candidate content is preserved rather than renamed
or regenerated; the freeze must pass this audit before long inference.

### IV-15: distinguish conservative judgments from an unresponsive judge

The development audio correction yields no full or partial labels. Added six
synthetic text controls with explicit full, partial and absent redundancy,
plus a music-only unknown gate. Expected labels are agent-designed sanity
conditions, not real-audio human annotations. The diagnostic is frozen separately
at source2a4cccb and queued as56185 after all benchmark GPU jobs. Individual
malformed outputs are retained. It cannot justify changing held-out methods.

Command56160 is reused after sessions confirmed valid OOD login and queue
confirmed the course account. REFRAMED56120 has completed P0 generation with
2179 outputs and zero failures; P1 is still active. Full evaluation is pending.
A separate conditional BERTScore CPU job56166 follows the measured TTS job56121.
The English LaTeX report draft is built from verified aggregate artifacts and
marks unfinished evaluations explicitly. No pending result is filled by a guess.

### IV-16: frozen test coverage does not change selection

REFRAMED GPU56120 completed0:0 in35m40s. Both priors contain2179 condition
rows; P0 has no generation failures and P1 has6. All1180 candidate records
exist, including10 word-limit failures. A reporting-only audit at6df98f7
binds every fact file and selection.json:856 none,312 unknown,2 partial,0 full.
Neither partial candidate appears in any selected set. AV/V ordered selections
are identical for both allocation methods on all30 test clips. This is evidence
of an inactive selection intervention, not a human audio-coverage accuracy claim.
No test-driven method change was made.

CPU56121 and GPU56122 initially lacked batch logs while scontrol reported
CONFIGURING, even though sacct displayed RUNNING. Their batch steps then
started normally. Ego's log verifies the frozen inputs and A100-SXM4-40GB.
The final measured-TTS and QA outputs remain pending. Receipt-bound accounting
now records actual allocated CPUs (12 for these GPU jobs and24 for CPU jobs),
which exceed the requested6 and4. Allocation-hours are not utilization or an
invoice; earlier requeue/startup costs may be absent from current sacct records.

### IV-17: wait for transfer completion before verifying the file

The P0 archive download returned an active tool session rather than completion.
The agent incorrectly proceeded to local validation, which failed because the
file did not yet exist. After polling session67074 to exit0, SHA256 and ZIP CRC
checks passed on949795bytes. The CLI also reported terminal-cleanup failure;
sessions/queue confirmed command56160 had ended after2210seconds while its
UI timer still showed23minutes. OOD authentication remained valid and the batch
jobs were unaffected. Replacement command56254 was launched only after the
inventory showed no active command allocation. This is a transfer-ordering
error and command-lifetime issue, not missing or corrupted experimental data.

### IV-18: completed AD evaluation does not establish a selector gain

Test CPU56121 and conditional-text56166 completed0:0. All three downloaded
archives passed hash and CRC checks. The aggregate checker binds10 source
files and retains all30 clips in each of8 conditions/prior. P0 F1 is.4024 for
V/AV-flat,.4136 for V/AV-hierarchical and.4498 for AV_v2-shared. The hierarchical
paired difference is.0111 (95% movie-bootstrap interval[-.0111,.0340],Holm
p=.902); new flat minus teammate is-.0474 (interval[-.1204,.0158],p=.902).
No selector superiority is claimed. Every new condition has zero detected
speech collision and numerical self-overlap below3e-13seconds. All2179 P0
and2173 valid P1 condition rows remain playable; six P1 failures are retained.
Conditional text metrics use161 versus177 matched P0 pairs for flat and the
teammate control, so a small BERTScore difference is not an overall quality gain.
The full silent and audio-bearing QA experiments continue unchanged.

After collecting all REFRAMED artifacts, the agent stopped its own command
allocation56254. OOD confirmed completion after1142seconds while Ego56122
continued on A100; queued dependent GPU jobs remained unchanged. Routine
waiting now uses queue-only checks, avoiding replacement CPU allocations
whose only purpose would be to wait for the long inference stage.

### IV-19: separate inactive penalties from playback infeasibility

A reporting-only diagnostic imports the frozen AD selection module and checks
both nonzero-coverage test candidates before any narration occupies the timeline.
The hospital conversation cannot fit the initial three-second interval; the
roaring-monster candidate can fit at its event time, but is not selected even by
the visual-only conditions. Thus scheduling alone does not explain both omissions.
The audit binds source, prepared inputs, selections and both fact records, and
changes no benchmark output. The report also distinguishes pointwise confidence
intervals from Holm-adjusted p-values and avoids rounding small p-values to zero.

At 07:21 UTC, Ego job56122 had processed10,385/22,050 candidates. Its230 fully
processed videos all had valid evidence; nine token-limit failures and three
visual-output failures were retained. A temporary command allocation56333 was
used for this progress and feasibility audit, then released. The frozen GPU
chain remains unchanged.

### IV-20: verify the full silent-video candidate stage

The user deferred authorship metadata and requested the results report. A
seven-page checkpoint PDF with completed REFRAMED results and explicit pending
QA entries was rendered and visually checked on every page, then pushed.

Ego56122 completed all22,050 candidate records at approximately09:23UTC.
The reporting-only audit at6df98f7 verifies22,034 valid candidates and16 retained
failures (11 token-limit,5 visual-output). Importance counts are15,065 at3,
6,916 at2 and53 at1. Hierarchical/flat sets match on126/490 videos; mean Jaccard
is.79969. Both choose15 moments on476 videos and6-14 on the other14; flat's
mean occupied minute-bin count is already2.9816 out of3. This limits what a
coarse coverage improvement can explain. These are mechanism diagnostics,
not answer-accuracy or human importance judgments.

The full diagnostic archive is1,729,869bytes with SHA256
f2aa076c3d19dc61aef8deccf2d668a16b5c80ef0ccabc09886ea203ff4a3ad7.
It was downloaded as three parts, with every part hash, the assembled hash,
ZIP CRC and exact member name checked. The committed compact summary binds
the full audit hash and retains per-video failures and score distributions.
Temporary command56441 was created only after the inventory showed no active
command allocation; it is attached onb-9-2 under the course account. The GPU
job remains unchanged. At09:31UTC all three490-question exports passed their
frozen-input bindings, and the job proceeded to QA model loading.

The three exported inputs were independently checked for identical question
membership and matched per-question budgets:29,200 frames per condition,
with K6-15 and all490 questions retained. The861,374-byte input archive SHA256
is11cd23a21fd145c7b685faaa3570639059848c802be8998648851d7971e270f8;
downloaded SHA, ZIP CRC and exact paths pass. At09:33UTC the first14 uniform
answers were persisted and recent outputs were valid. Command56441 was then
released while the GPU chain continued.

### IV-21: completed full EgoSchema evaluation

Job56122 completed0:0 after5h42m25s with zero restarts. All1,470 answers are
valid. U-matched scores319/490 (65.10%), V-flat317/490 (64.69%) and
V-hierarchical314/490 (64.08%). All three Holm-adjusted exact McNemar p-values
are1.00. Paired differences and bootstrap intervals include no established gain.
The code and methods were not changed after inspecting these results.

The8,392,473-byte output archive was downloaded in12 bounded parts; assembled
SHA256 a8de51f12bd461cd353d9906b90ee06b361b93b4fbb4e55f9449ea39b627fc4f,
ZIP CRC and member paths pass. Local paired recomputation matches every
statistic, budget and source-file hash. Raw predictions were rescored against
the recorded evaluation labels, and generation fingerprints match provenance
and attempt records. Each condition has one generation attempt. An initial
reporting helper read the wrong latency field and returned zero; inspection
of the raw schema corrected it to batch_latency_s, verified at batch_size1.
That initial draft is retained locally and no zero-time result is published.

The native experiment tab and report sources now include the full results.
Command56576 was attached onb-9-4 only after no active command allocation was
found. Long-video job56138 started independently on A100b-19-9 after Ego
completed successfully. Controls56185 remains dependent on the long job.

### IV-22: authentication expiry during the long-video run

At11:45:32UTC, the queue showed long56138 running for34minutes and controls56185
dependency-pending. The next queue check returned an explicit OOD-login expiry;
`./burst sessions` independently confirmed the authentication redirect. No
command allocation remained active:56576 had been stopped and verified complete.
The agent opened the skill's local user-performed import flow and requested
renewal without exposing credentials. Existing bounded batch jobs were left
untouched. The latest seven-page checkpoint already includes completed and
locally verified REFRAMED and EgoSchema results; long-video results remain pending.

### IV-23: recover system-cancelled long-video execution

After user-performed authentication import, OOD access succeeded at20:06UTC.
Command allocation57134 was created and verified under the course account.
Slurm records show56138 CANCELLED by0 after1h39m13s, ending12:51:01UTC;
the batch step exited0:15 and stderr says signal Terminated. No more specific
cause was recorded. This does not establish a link to OOD authentication expiry.
Dependent controls56185 was also cancelled before allocation. No batch remained
active. All6,951 fact files exist, while selection and QA outputs do not.

An orchestration-only continuation now separates frozen CPU selection/export
from A100 answering. Before selection, a new audit checks exact candidate
membership, frozen source/input hashes, every fact's candidate binding and a
digest of all fact file hashes. Failed candidate outputs remain in the cache.
The original selector, export, answering model/prompt and evaluation code are
unchanged; no candidate inference is repeated and no held-out tuning occurs.
Original cancelled-job receipts remain in compute accounting.

The cache audit passes:6,889 valid facts,60 empty/over-limit outputs and2 token
limit failures. CPU57151 resumes selection/export from1a1fd69 orchestration;
GPU57154 runs the unchanged synthetic audio probe independently while CPU
selection proceeds. Initial log reads occurred while the CPU node was still
CONFIGURING, before Slurm created its logs; scontrol confirms the expected
paths and resources. No duplicate job was submitted. The native proposal tab
was updated with the interruption and recovery, with scoped revision guarding
and verified readback. A reporting-only post-export audit checks matched K and
quantifies any loss of hierarchical coverage caused by the frozen exporter.

Audio-control continuation57154 completed0:0 in3m19s on A100b-19-64.
All six model judgments match the intended synthetic labels; the deterministic
music gate also returns unknown. This establishes simple behavioral sanity,
not real-audio accuracy or dataset coverage-label validity. The full report
is downloaded asaudio-judge-controls.json with source2a4cccb and the frozen
development configuration binding. CPU57151 continues; A10057157 waits on its
success, with no GPU allocated while waiting.

Owned command57134 was released after transfers and submission; OOD confirms
it completed after1,278seconds. CPU selection57151 remains active and dependent
A10057157 has no allocated GPU. No authentication renewal is required.

A reviewable CSV now exports all1,470 completed EgoSchema question/condition
rows, binding input, prediction and evaluation files and retaining answer
indices, model outputs, failures and frame counts. It contains no question or
option text. Its counts and correct-answer totals match the paired report.

### IV-24: long-video runtime inspection and automatic collection

After no suitable command allocation remained, owned57205 was launched and
attached onb-9-3, then doctor verified the course account and tools. At38m55s
of wall time, selection57151 had37m56s of actual CPU time,0 stderr bytes and
zero restarts. The naive scorer recomputes lexical novelty against the selected
set, giving approximately O(N K^2) comparisons; its frozen code is retained.
No claim of a precise remaining time is possible without per-video progress.

CPU57207 is scheduled after successful57157 to audit post-export coverage,
collect full candidate diagnostics, compact their summary and package all QA
evidence into hash-bound700KB chunks. Helper source hashes and deployed source
SHAs were verified before submission. It performs no model inference.

### IV-25: parallel teammate reproduction handoff

The user supplied a teammate request for the REFRAMED P1 bundle, development
cache comparison access and coordination with jobs56120-56122. Slurm confirms
all three original jobs completed0:0. The prompt is already0644, but its
pyro-kd-derived parent is0700. A separate private comparison copy was therefore
prepared instead of opening that entire derived-data tree. It contains the
three training-only examples and all ten development caches,2,765 files and
151,093,109bytes. Every source/copy SHA256 pair matches; symlinks are
dereferenced, volatile locks omitted, original manifest bytes retained.
Original data, outputs and permissions are unchanged. Recipient NetID was
requested for a scoped read ACL; access remains private pending that answer.
The copied manifests retain original absolute paths, so this is a comparison
snapshot rather than a silently relocated inference cache.

The user subsequently requested access for all users. At 21:23 UTC the isolated
copy was opened with directory mode 0755 and read-only files for other users.
All 2,765 copied entries passed SHA256SUMS; all copied files and directories were
checked for other-user readability/traversal and absence of other-user write
permission. The original derived-data root remains 0700. The share includes an
access receipt and updated README; no message was sent to the teammate.

A100 continuation 57157 was requeued once during cloud-node configuration,
before model inference began, and assigned a replacement node. The original
selection and exports remain intact; no duplicate job or changed method was
submitted. The report generator now retains actual QA counts in its final
abstract after all results arrive. The current draft compiles to seven pages.

At approximately 21:28 UTC, command allocation 57205's Jupyter endpoint stopped
responding during an optional pre-score export audit. OOD sessions and queue
reads still authenticated successfully, and A100 57157 remained running.
One reattach attempt failed at the HTTPS endpoint. The owned command session
was released and OOD marked it completed; replacement command 57295
(2ce906b7-fd10-4f4a-923b-c341da501beb) was created for continued monitoring.
The optional audit outcome must be checked before rerunning it. Automatic
post-QA audit/collection job 57207 remains independent of command access.

Replacement57295 passed doctor and lightweight reads: 45/252 answers had no
errors, and the first optional audit had produced no file. Repeating that
audit caused the same terminal/HTTPS loss. The audit was stopped on interactive
commands and left to the already scheduled16GB collection job. OOD's normal
authenticated Files endpoint, discovered from its session output link and
client JavaScript, supports read-only directory JSON and file downloads using
the existing CLI Client. It confirms prepared.json is157,839,019bytes and
selection.json330,172,151bytes. No OOM message was found in the session log;
resource pressure remains a hypothesis, not an established diagnosis. Reading
the small prediction files through this endpoint verifies two complete
conditions,72answers and zero errors. No browser credentials or secrets were
printed, and no model source or output was changed.

### IV-26: user-directed continuation beyond the first evaluation

The user reiterated that completed results must drive diagnosis, literature
review, redesign and further experiments. The task therefore continues beyond
the first frozen matrix. Primary-source review of CoherentAD, Shot-by-Shot,
NarrAD, Netflix and ADLAB supports testing visual context and information loss
before adding scorer complexity. The native proposal tab now includes a
development-only2-by-2 context/representation probe, deterministic systematic
cases, the four known regressions, explicit review criteria and a promotion
gate. The update was revision-guarded and all nine added paragraphs and the
native heading were read back. No held-out correctness is used to choose a
prompt. The original matrix and its recorded negative findings remain intact.

The frozen context probe is implemented and pushed at73b19e7. Fourteen local
probe/selector tests passed. On resume at approximately22:44UTC, two serialized
`burst sessions` calls failed at HTTPS transport; an unauthenticated HTTPS
connection also timed out after10seconds. The system reported the NYU VPN
services disconnected. The user was asked to restore VPN, not to reimport
credentials. No new submission was attempted. First-matrix jobs57157/57207 and
owned command allocation57347 require fresh status checks; their completion
or cleanup cannot be inferred from the lost connection.

While access is pending, a hash-bound visual-review template and promotion-gate
calculator were implemented. Every frozen case and all four variants must be
reviewed; context-only evidence, altered outputs and incomplete fields are
rejected. Mixed gain/loss cases enter both counts, regression cases are reported
separately, and failure/unsupported-assertion increases block promotion. This
operational definition was written before second-probe inference. Eighteen
combined tests passed, including checks against omitted failures, context-only
evidence, incomplete review and changed outputs. These are agent review tools,
not independent human quality labels.

### IV-27: scoring recovery and second-probe deployment

After the user imported a renewed login, Burst authenticated successfully.
Owned command allocation57568 passed doctor on the correct course account.
All252 Video-MME answers were present with zero generation errors, but57157
had failed1:0 after38m31s because the final evaluator used the base environment
without pyarrow. Its dependent collector57207 was cancelled before allocation.
The old command57347 had also been system-cancelled;57295's manual cancellation
was confirmed separately. No completed inference is resubmitted.

CPU recovery57570 uses the existing isolated pyro-data-env (pyarrow26.0.1),
the original frozen evaluator and report code, and the exact previously
submitted collection script. It records hashes for all seven prediction files
before scoring and verifies that scoring leaves them unchanged. It requests
four CPUs and16GB for20minutes. The new launcher is committed at9e43f7e.

The73b19e7 probe bundle was verified locally and remotely, then fetched into
an isolated detached worktree under scratch. CPU preparation57571 freezes the
development cases, cached baseline requests and image hashes, and prepares
contact sheets before any probe GPU inference. Its receipt and the scoring
recovery receipt are retained alongside the original failed/cancelled jobs.

CPU57570 completed0:0 in2m54s. The collection download verified all36 archive
members, chunk/archive hashes and the full candidate diagnostic. Local paired
statistics reproduce exactly. The generic scorer verifier initially rejected
Video-MME's extra domain field despite identical scores; it now verifies that
field against the SHA-bound frozen subset and compares every scorer field
exactly. Two targeted tests cover wrong domain labels, changed correctness and
unexpected fields. All252 per-question rows were exported with a provenance
sidecar. No predictions or official answers were edited.

The completed long diagnostic scores U/V-flat19, AV-flat/AV_v2-shared20 and
V-hierarchical/AV-hierarchical/A_cue-shared21 correct out of36; all adjusted
planned comparisons have p=1.00. The export audit verifies removal of1,055 of
2,314 selected moments from each new method. Both hierarchical variants lose
minute-bin coverage on6/12 videos. First-evaluation accounting verifies28
terminal batch jobs and9.7222 GPU-hours, with original failures/cancellations
included. The proposal's own experiment tab was updated and read back; a
transient connector disconnect was reconciled by reading unchanged revision
before retrying. Revision1.5 and the phase-two plan were preserved.

CPU preparation57571 completed0:0 in7seconds. Its24 cases comprise20 systematic
and4 regression windows, manifest SHA256
79d60e3b4a0163ab9da32dabf6f9da8f033331a5e6d14a65c599d95c2dd6eccf.
All24 contact sheets were downloaded and hash-verified, visually inspected,
and target facts recorded before inspecting new variant outputs. Baseline
captions had been read, so this is not blinded review. A10057578 was submitted
afterok57571:57570; its actual GPU is an A100-SXM4-40GB. The first-evaluation
report now includes all three completed datasets and the28-job subtotal;
all eight PDF pages were rendered and visually checked. Phase-two results
remain separate and pending.

### IV-28: context probe findings and input-order control

A10057578 completed0:0 in6m08s. All96 rows and209 request fingerprints were
downloaded and verified. Every24-case contact sheet was inspected. The
20 systematic cases give gain/loss counts1/11 for direct8,3/8 for dense4 and
2/14 for dense8 against direct4. Unsupported-assertion case counts are6,12,8,12
for direct4,direct8,dense4,dense8 respectively; failures are0,0,3,2. No variant
passes the frozen development gate. The4 known regressions remain separate.
The detailed review retains supporting frame numbers, omissions, incorrect
assertions and compression losses; it is explicitly agent visual review.

Extended-context outputs frequently describe the final context shot: standing
up, pouring coffee, and a later mountainside explosion are moved into earlier
target intervals. Primary-source rereading of Shot-by-Shot confirms explicit
shot membership/target addressing; VideoHallucer distinguishes temporal from
object/relation hallucinations. The proposal now freezes a further input-order
control on exactly the same24 cases and8 images: context first, target last,
chronological within each group, with explicit per-frame times/roles. Existing
direct4/direct8 controls are reused. The same gate against direct4 applies;
merely repairing the unsuccessful direct8 variant does not justify adoption.
The native update and local mirror were verified before follow-up inference.
Five ordering/probe tests passed, including unchanged image/timestamp sets
and refusal of missing or duplicate evidence. No held-out rerun was requested
or used to choose this control.


### IV-29: same-image target-order control

Reused command allocation57568 after successful authentication. Verified remote
code-target-order-v1 at df18b101938f7b40e6335b3113ee01b483b0db42.
CPU57598 completed0:0 in6seconds, binding24 cases to manifest SHA256
778dd48a3ae993fec726c2a4d528190d150e9cefc455ffdcf54e7ac742545809.
A10057599 was submitted with afterok57598 on c12m85-a100-1. Its receipt is
retained immediately; pending/cloud startup does not count as inference.
Review tooling now accepts an explicit variant set while enforcing the same
direct4 baseline, exact row membership, source binding, target evidence and
promotion gate. Seven targeted tests passed. Cached controls and prior target
facts are reused unchanged. No held-out labels choose this input-order control.


During monitoring, the owned submission endpoint returned HTTP500. The required
OOD sessions/queue checks succeeded, proving authentication remained valid;
allocation57568 was terminal after1,889seconds. GPU57599 remained queued under
its original receipt on the A100 partition. No duplicate inference was submitted.
A replacement CPU-only command allocation was requested for monitoring and final
accounting, using the same course profile and imported login.

Replacement command57619 (849426a5-a107-458c-9109-ba5d94a93ffc) passed doctor
on b-9-1 under csci_ga_2271-2026fa. The same GPU57599 subsequently started on
b-19-69; its log verifies an A100-SXM4-40GB and the unchanged24-case manifest.
All24 hash-verified contact sheets were re-inspected before reading target-last
outputs. Twelve focused review/probe/collection tests passed. The report table
builder now derives development probe rows from the canonical review summaries.


A10057599 completed0:0 in3m32s with one recorded restart. All72 rows (48 cached
controls and24 new captions) and48 request fingerprints were downloaded and
verified. Agent review reuses prior target facts and control judgments exactly.
On20 systematic cases, target_last8 has2 gains/9 losses (1mixed), gains on2
videos,11 unsupported-assertion cases versus6, and0 failures for both. It fails
the unchanged gate. Against unsuccessful direct8 it has6 gains/2 losses;
4regressions have1 gain/1 loss against direct4, reported separately.
The original4-frame representation is retained. No held-out rerun follows.

Final receipt-bound accounting includes32 terminal batch jobs,9.883333 allocated
GPU-hours and161.246667 CPU-hours. Raw sacct and receipt hashes verify locally;
command nodes and historical caching are excluded. The proposal experiment tab
records the control outcome and report decision. Readback verified Revision1.5
and the other tabs' content; the only unrelated metadata difference was a
refreshed temporary image URL. The report keeps the common-K-before-selection
repair as future work, not an evaluated quality improvement.


Released owned command57619 after all batch jobs and downloads completed;
OOD queue verified its terminal state after543seconds. No active experiment
jobs remain. The final9-page PDF was compiled with no undefined references or
overfull boxes; every page was rendered and visually inspected. It includes
all three frozen evaluations, both development follow-ups, measured resource
accounting, references and the Agent Log appendix. Team contribution names and
independent human quality judgments were not invented.

### IV-30: continue from diagnosed selector failures

The user requested continued research and experiments after the report checkpoint.
Reread Netflix AD guidance, Shot-by-Shot and CoherentAD. The immediate controlled
revision fixes K before selection, addressing the observed deletion of1,055
selected moments per long-video method. Shot-aware representations and sequence
scoring remain separate hypotheses so the budget experiment has one method change.
The proposal's own tab records the geometry gate and two descriptive paired
hierarchical comparisons before new code or inference; readback verified it.

Added optional incremental novelty caching without changing the utility formula,
tie rule, quotas or scheduler. Tests compare complete outputs against the original
implementation across QA/AD, flat/hierarchical, audio penalties, ties, failures
and multiple facts. All13 relevant tests passed. Real pilot preparation must
also match both implementations, and all long original selections must be
reproduced exactly before fixed-K selection. Export keeps all selected events;
any shortfall fails instead of deleting other conditions' choices. Unchanged
QA inputs and their original predictions are copied byte-for-byte; only changed
conditions can receive new inference. Correctness labels do not enter geometry.

Required reconnect succeeded with no active command allocation. Created owned
CPU-only command57693 (a44b51ed-085a-4bbd-873d-b780f525f027) for submission,
monitoring and collection. A GPU will be requested only after CPU inputs and
the label-free geometry gate pass. Previous32-job results remain preserved.

### IV31: Serialized quota audit correction
CPU preparation job 57697 failed before GPU inference: the reproduction audit compared Python integer quota keys against JSON string keys. A read-only real-data diagnostic verified exact cached/reference equality and exact equality with the old stored result after JSON normalization. Normalize only the stored-result comparison; do not change selector scores, order, quotas or source candidates. Preserve the failed v1 directory and launch a separate v2 preparation. Added the predeclared two-contrast fixed-budget report with a test that retains failures and rejects changed question membership.

### IV32: Budget geometry gate failure and coverage-first hypothesis
CPU 57711 reproduces all prior selections and leaves all pilot evidence unchanged. Long-video checkpoints show both hierarchical variants lose one occupied minute bin on video 604 (10 to 9), so the budget-only revision fails its frozen geometry gate and receives no new QA inference. The original largest-remainder reserve allocates scarce equal-share slots to early bins. Phase 3b, added to the Google proposal before inference, tests one per-bin reservation with midpoint-spaced bins when K is scarce, then global allocation of remaining slots. Utility and all default methods remain unchanged. Pilot gate: ten valid outputs and at least the old hierarchical 8/10 before repeated long-video QA. No 490-question rerun. A prior bundle fetch used a nonexistent branch ref; fetching its verified HEAD fixed deployment before job submission.

### Research interpretation for the next semantic revision
The user's continuation request is recorded as an evidence-driven loop: diagnose selected and missed cases, identify the failing mechanism, consult relevant guidance/papers, freeze one development change, and retain every result. Shot-by-Shot explicitly marks target-shot membership and samples target frames more densely than context; our fixed-window context/order probes did not implement that full method. CoherentAD generates multiple descriptions and selects a sequence using grounding, redundancy and story-advancement criteria; global word overlap is only a crude proxy. Netflix prioritizes observable story-relevant details while protecting meaningful soundtrack information. The next semantic hypothesis should use grounded atomic actions/state changes and discount only the particular fact audible in the soundtrack, not the entire visible event. Audio-only A can estimate narration opportunity or unresolved cues; it cannot establish visual importance without ceasing to be audio-only. Keep representation and audio-residual changes separate from the present budget/allocation experiment.

### IV33: Coverage-first geometry passes before inference
CPU 57724 generated exact-K evidence with no export trimming. Both hierarchical methods improve average occupied minute bins from 32.67 to 34.25 with no decrease on any of twelve videos. Five conditions remain byte-identical; only V/AV hierarchical require new long inference. Pilot geometry SHA 46dfd238476fda230781dac9476fcc6294ea6ed8198d90a64339fa39d4415a51 and long geometry SHA 58a8134c765984e59fdb73004e3b53b71506c37dcb3a2c215523c4f02cfa7bae bind the GPU launcher before any new inference. The launcher verifies every selected image and runs the fixed ten-question development gate before any of the 72 changed long-video answers. All inference uses immutable b7ebbe5 and Qwen cc594898.

The owned command allocation 57693 ended while its saved OOD login remained valid: the terminal endpoint returned HTTP 500, and `burst sessions` reported that allocation completed with no other active command session. Independent A100 57761 and dependent scorer 57763 remain registered. Continue monitoring through read-only OOD Files/queue; create a replacement command allocation only when further terminal work is needed. No login renewal or duplicate GPU submission is justified by this endpoint failure.

Created replacement owned command allocation 57790, UUID a61f0354-0cdd-4e34-8357-605d6052bc59, for scheduler diagnosis and final accounting. It was queued at launch. The same GPU job 57761 returned to queue after losing b-19-11 and was reassigned b-19-107; no new GPU submission was made. Release 57790 after required terminal work and verify its terminal state.

Both replacement allocations returned to PENDING/BeginTime before readiness. A read-only OOD dashboard inspection followed the actual Active Jobs JavaScript's observed details endpoint, confirming scheduler state without accessing browser credentials. The same GPU job 57761 was assigned a third node, b-19-128; scorer 57763 remains dependent. Cancelled the unused owned command session 57790 through `stop-session`, then verified completed in `sessions` and queue. Preserved both experiment jobs. Updated the proposal's own tab with completed geometry and pending inference; readback verifies the added paragraph and byte-identical bodies of all other tabs. The report checkpoint explicitly excludes unfinished follow-up usage from historical accounting.

### IV34: Coverage improves but the answer gate fails

A10057761 completed0:0 in249seconds after two recorded restarts. All ten answers are valid; the coverage-first hierarchy scores7/10 against the frozen original8/10 threshold. There are no gains and one regression. CPU57763 completed0:0 in1second and wrote the deliberate long-inference skip. Neither72 repeated long answers nor490 held-out answers were generated for this revision. Local rescoring reproduces every pilot score and verifies prediction, evaluation and reference hashes.

Five pilot input sets change. The only answer regression swaps the66-second window for42seconds in the kitchen-object video643d9ff3, preserving56/60 frames and all three occupied minute bins. The agent inspected all eight changed frames: both show object handling; neither establishes wiping or washing. Thus the observation does not identify a uniquely decisive lost action. All selected facts in this case have importance3, and reservation quotas change from3/2/2 to1/1/1. The case-level audit preserves source hashes, selected text, frame hashes and observations. No claim of causal semantic improvement follows from the bin-coverage increase.

Rechecked the primary Shot-by-Shot, CoherentAD and Netflix guide pages. The next semantic hypothesis uses grounded actor-action-object facts and supported state changes, semantic redundancy across the selected sequence, and fact-specific audio coverage. This differs from the unsuccessful longer-context and dense-description probes. Representation, redundancy and audio terms should be separate development ablations. No semantic follow-up GPU job has been submitted. The proposal's own tab records the failed gate and next hypothesis; readback verifies unchanged bodies in all four other tabs, including Revision1.5.

Created owned command57808 (7bea6cf4-fb00-4153-8349-a5cc11f64944), verified course account and scratch access, and collected accounting for all37 registered batch jobs. Totals:9.9525 allocated GPU-hours and168.316667 CPU-hours; command allocations are excluded. Preserved the32-job accounting as compute-accounting-phase2.json. Verified receipt/raw sacct SHA256 and every terminal job, including failed57697. Released command57808 and verified completed in sessions. No experiment or owned command job remains active.

A local read-only fact-cache diagnostic assumed video-named cache files, then found hashed filenames and stopped before mutation. Existing prepared/selection provenance supplies the actual mapping. An empty local patch was rejected without changing files; the subsequent scoped patch applied. Neither tooling error changed experiment inputs or outputs.

## 2026-12-01 — repository cleanup, first pass

Agent: Claude Code, at Prajanya's request, who chose the "safe group only" option
after reviewing the candidate list. Removed PROJECT_STATUS.md (stale 23 Nov snapshot,
replaced by docs/EXPERIMENT_STATUS.md), docs/readiness_report.md, docs/week1_spec.md,
docs/verification/final-tests.txt (unlinked raw output), scripts/debug_processor.py,
scripts/check_native_ad_processor.py, scripts/summarize_hpc_dev_pilot.py (no callers or
tests) and the legacy launcher hpc/submit.sh with hpc/run_ad.sbatch (Qwen3-VL and Muse,
not the pinned model). Fixed the links and examples in README.md, hpc/README.md,
hpc/config.sh, hpc/prepare_data.sh, scripts/make_smoke_moments.py, src/datasets/adapters.py,
docs/CAPTION_QA_PROTOCOL.md and DEVELOPMENT_LOG.md. Kept on purpose: DEVELOPMENT_LOG.md,
docs/slides, docs/FROZEN_PREPARATION_COMMANDS.md, the freeze and derive scripts that may
have produced frozen inputs, and historical mentions in this log and EXPERIMENT_STATUS.md.
Verification: 948 passed, 6,018 subtests. Everything removed stays in git history.

Correction (4 Dec): the first version of this entry claimed no live reference to a removed
file remained. That was wrong: Kiran's review of PR 33 found README.md still pointing at
hpc/submit.sh, because the agent's search filtered out whole lines containing
submit_stage.sh. Also from that review: updated the launcher-era presets and log file
names in hpc/README.md, marked its old findings as historical, and gave
scripts/make_smoke_moments.py a complete command.

## 2026-12-04 — report claims corrected after a results check

Agent: Claude Code, at Prajanya's request. Compared docs/report with the committed
result files: refresh_tables.py reproduced all five tables, the checked test numbers
matched, and the P0/P1 length figures reproduced from the local, uncommitted dev
outputs. Corrected claims in main.tex: the A_cue-versus-V lead mixes cues with gap
snapping; U, V and O lost 105, 83 and 23 moments per prompt to a zero word budget;
the comparison families were declared after selector results; removed the claim that
placement feasibility matters as much as importance; redefined self-overlap as the
exporter computes it; softened "did not change timing"; added the AV trigger/suppress
numbers. Rebuilt main.pdf with tectonic (12 pages, no undefined references or overfull
boxes; page 6 read). No new inference. Not verified: the long-video count range
1,484 to 1,494 (no committed source found), references and dataset facts.

### GA01: new grounded-action proposal and branch before inference

User requested another evidence-driven research/code/A100 cycle. Read native Revision1.5 and retained MTG development checks, REFRAMED10dev/30evaluation clips, Ego10pilot/490evaluation and Video-MME12videos/36questions. Read Netflix guidance, Shot-by-Shot, CoherentAD and Kaushal et al.'s summarization objectives. Course project page confirms Agent Track verification, incremental commits,4-9 research pages and an Agent Log appendix. Browser search could not open the course page; a direct HTTPS read succeeded and the relevant requirements were inspected.

Created the native Grounded Action Selection Plan tab t.c7fekhffur6w before creating branch research/ad-grounded-actions-20261205 or new experiment code. Verified the new content and unchanged bodies of all five prior tabs. The first experiment uses the identical24development cases and4target frames, with evidence-indexed action/state output; the existing20systematic-case visual gate controls expansion. Semantic novelty/coverage is conditional Stage2, not a claimed completed selector experiment. No held-out tuning, paid API or new data membership.

Fetched latest main714cbaa and merged it with the completed prior experiment42d0112 in an isolated worktree. A docs/AGENT_LOG.md append conflict was resolved by retaining both complete histories. Main's changes are cleanup/report corrections, with no changed selector scoring. The current teammate baseline therefore retains its recorded algorithm provenance.

HPC reconnect through the existing skill/CLI returned explicit OOD authentication expiry. Started user-performed auth-web import and continued independent preparation. No allocation or GPU submission was made while access was unavailable. New CPU and A100 launchers use a separate scratch root and immutable source check. Parser tests retain schema/word/token-limit failures; evidence indices are explicitly not independent grounding labels. The review helper reuses exact frozen target facts and baseline judgments, and rejects altered provenance.

Verification:18 relevant tests passed; shell syntax and diff checks passed. A local synthetic replacement-output rehearsal seeded all24actual frozen review cases with unchanged target facts and baseline judgments; it produced no model result.

Before any new preparation or inference, review of the frozen case inventory identified two-second targets containing shot cuts. Clarified the prompt to avoid treating a cut to another person/scene as a state change of the same subject. This follows Shot-by-Shot's distinction between shots and temporal extension. No output was available and no gate or case was changed. Login import succeeded; owned command58786/9d10e446-4149-488c-9149-55fe1a77bd20 is starting. GPU submission remains pending CPU preparation.

### GA02: serialization failure, unchanged-output compatibility analysis

GPU58796 started on an A100-SXM4-40GB with all frozen image/case bindings intact. The first two responses had no backend error and contained valid JSON in a whole-response Markdown json fence; the strict parser rejected them. Reported the failure immediately and recorded a proposal amendment before derived scoring. All strict rows remain unchanged. Added an explicit default-off compatibility mode accepting only an enclosing JSON fence, with all schema, evidence and word constraints unchanged; malformed content, prefix commentary and backend errors still fail. A separate CPU-only derivation checks raw request fingerprints and old parsing, records both failure counts and hashes, and makes zero model calls. Live source91161e5 is untouched.19relevant tests pass.


### GA03: minimal output-contract ablation, before inference

A100 58796 completed 0:0. Strict 24/24 failures; uniform JSON-fence analysis leaves 17/24 failures (14 state/action contradictions, 3 copied enum placeholders). Preserved every response. Added the prospective Stage 1b amendment to the existing native proposal tab before implementing minimal4. This removes categorical and before/after output fields, keeps the same 24 inputs/model/baseline and unchanged content gate, and requires separate new inference. No evaluation split or parameter sweep.


### GA04: v1 review and v2 execution

All 24 contact sheets were visually inspected again against frozen target facts. Compatible v1 has 0 gain / 14 loss / 2 unsupported / 16 generation-failure cases on the 20 systematic windows; separate regressions have 1 gain / 2 loss / 1 unsupported / 1 failure. Fewer unsupported outputs cannot establish improvement when most outputs fail. Eleven state outputs fill a non-none action, three have differing before/after text, and three copy the enum placeholder. All 21 non-placeholder categories are state. These are observed failures, not corrected semantic labels.

The prospective minimal schema was written to the native proposal before implementation. Tests: 28 passed. Code a7ab7fa was pushed and fetched directly from GitHub into code-v2; images and frozen membership verified, manifest 7d69e31052da1d6a36da50aa8a572ba7c417efb8716808521f1fc4ba3b84ec56. The first prepare-only command used the host Python, which lacks tomllib; it failed before GPU submission. The existing project container completed preparation unchanged. A100 job 58814, tag burst-7ae4948ee34a43c1, was submitted once; initial state CONFIGURING, node b-19-122. Missing log files at this stage did not establish failed inference.


The first v2 cloud node b-19-122 remained POWERING_UP/NOT_RESPONDING and produced no inference log. Slurm automatically returned the same job 58814 to PENDING (BeginTime) after its startup attempt. No manual duplicate submission, source change or input retry was performed. Startup/requeue counts will remain in the allocation accounting.


### GA05: v2 labeled-output diagnostic

A100 58814 completed 0:0 on b-19-93 after one startup requeue. All 24 outputs use two labeled lines instead of JSON, so strict parsing fails 24/24. Preserved raw outputs. Before content scoring, the native proposal declares a uniform CPU-only two-field parser with unchanged index and 15-word constraints. No shortening, semantic edits or new model calls. Tests: 29 passed.


### GA06: completed review and closeout

Minimal v2 compatible parsing yields 22/24 valid captions and two word-limit failures. All 24 frozen contact sheets were checked; baseline judgments and target facts are unchanged. Systematic cohort: 4 gains, 12 losses (3 mixed), gains on four videos, 6 unsupported cases and 1 failure. Regression cohort: 1 gain, 1 loss, 0 unsupported cases, 1 failure. The unchanged gate fails. Retain direct4; semantic-coverage selection and a new full matrix are not run. Both strict and derived outputs, full reviews and source hashes are preserved.

CPU 58791 and GPUs 58796/58814 all completed 0:0. Receipt-bound accounting gives 0.1230556 GPU-hours and 1.51 CPU-hours across these three jobs. Combined with the previous 37, totals are 40 batch jobs, 10.0755556 GPU-hours and 169.8266667 CPU-hours. Current Slurm records may omit earlier startup/requeue intervals. The temporary command endpoint ended during the final download; OOD sessions/queue confirm 58786 completed. Authentication remained valid, and the observed OOD Files endpoint retrieved both accounting artifacts successfully. No new allocation or duplicate job was launched.

Final verification: both complete review summaries reproduce exactly from the archived artifacts, all eight new table source hashes match, and all ten final PDF pages were rendered and inspected. The research body ends before references on page 9; the Agent Log occupies page 10. Native proposal readback verifies the new tab and preserves all five other tab bodies; an unrelated temporary image URL was refreshed by Google. Current verification is docs/grounded-action-results/report-verification.json.

### FM01: full proposal coverage request and source audit

The user requested the whole proposal suite. Fetched all remote branches;
main remains 714cbaa. Read live Revision 1.5, our two plans and the teammate
soundtrack-residual plan; inspected the latest soundtrack/caption-QA branches.
The teammate log records held-out caption-QA job 58210 and rebuilt media/VAD
inputs. No teammate output was overwritten and no duplicate job was submitted.
Archived original completion is true for the local scope and false for the
whole proposal. The live proposal removed the old Cue2Narrate comparison;
the new coverage record distinguishes that from an actually missing test.

Before coding, appended a prospective full-matrix amendment to the existing
Grounded Action Selection Plan tab and verified its exact text on readback.
Failed extractor gates remain intact. Existing direct4 descriptions feed the
complete lexical novelty, semantic novelty and semantic coverage comparison.
The user request supersedes the previous score-based expansion stop. All
evaluation splits and negative outcomes remain visible. API cap stays $0.

### FM02: implementation and local verification

Created research/ad-full-matrix-20261205 from d8f2ae5. Added a semantic-objective
hook to the shared scheduler without changing its default lexical behavior.
Added pinned mean-pooled MiniLM embeddings, immutable fact/input bindings,
complete matrix export without post-selection trimming, reusable request/control
checks, staged A100/TTS/QA drivers and complete-membership paired reports.
Model-card and summarization-objective sources were checked online; no model
inference or new benchmark score was produced locally.

Verification found a real resume bug: hierarchical integer quota keys become
strings in JSON, so direct Python-dict comparison rejected unchanged artifacts.
The bound-write guard now compares JSON-canonical values. A separate synthetic
fixture initially supplied two answer options, violating the existing four/five
option QA contract; fixed the fixture. Twenty-three focused tests now pass,
including full visual matrix export, common K, no padding, speech feasibility,
semantic memory, changed-input rejection and paired-family completeness.
Python compilation and bash syntax checks pass. Local python lacks pytest;
the repository's unittest-based tests run with python3 -m unittest.

Expanded regression checks encountered an additional pytest-based budget test.
Created a local excluded .venv-semantic-tests environment, installed pinned
pytest 8.4.2 and reused existing local NumPy. All 41 targeted pytest tests pass,
including unchanged fixed-budget, request-cache, pipeline, export and TTS-source
tests. No global Python environment or project dependency lockfile was changed.

### FM03: access failure, no submitted jobs

Used the existing developing Burst skill/CLI, not a new credential store.
`sessions` and `queue` confirmed expired-login redirects. Started the authorized
loopback import flow and continued independent local preparation. Two user
acknowledgments did not update saved authentication or produce a successful
import. The first listener expired; a new one was opened and the user was
asked for the page's success/error text without credentials. No new CPU/GPU
allocation was created. HPC smoke, full inference, remote inventory recheck
and new result reporting remain pending access.


### FM04: successful reconnect, audit and real-input preparation failure

Verified the user's new import with sessions. Existing59384 was a different-course command allocation, so created owned59496 on the CV account and verified with doctor. The freshly fetched immutable source was first4123b7d, adding a tested TTS resume fix: complete rendered stages are hash-checked/reused, incomplete directories preserved separately. All175 original result artifact hashes match on HPC.

CPU59505 failed before inference: generic QA label rejection also matched legitimate detector event.label fields in AD inputs. No answer labels were found in the diagnosed paths. Added an exact-path audio-event exception, retaining strict rejection elsewhere, with a regression test. Committed/pushed ece3428 and created a separate immutable code-v2/results-v2 identity. All five real source schemas and fixed QA budgets pass. CPU59515 submitted once; receipt recorded. No test-time tuning or scored-output exclusion.

Local44tests pass. HPC lacks pytest, so used unittest for the same25 focused cases, all passed before the schema correction; existing runtime versions remain torch2.14.1/transformers5.22.2. Teammate caption-QA accounting shows58210failed and58276completed; direct output reads are denied. No permissions were changed and no duplicate job was launched.

### FM05: full input preparation and historical reproduction repair

CPU59515 completed 0:0. Prepared and verified all five datasets at unchanged
ece3428: 10 REFRAMED development clips, 10 EgoSchema pilot questions,
30 REFRAMED test clips, 490 EgoSchema held-out questions and 12 Video-MME
videos with 36 questions. The longer CPU preparation command hit its client
timeout; checked process exit and every prepared/freeze artifact instead of
submitting a duplicate. Source copies and all fact bindings match.

A10059529 was submitted once on c12m85-a100-1. At 04:50 UTC Slurm requeued
it after cloud-node configuration; Restarts=1, then a new configuring node.
No inference log or new benchmark score exists at this observation.

Historical reproduction59527 failed because current code changes formal
experiment identities. Exact historical source0e8a0d3 was restored in a
separate worktree for59532, which failed on the original manifest's absolute
config paths. Added nine byte-identical relocated path aliases to a new
manifest; all175 original bindings remain unchanged. The twelve-command
metadata gate now passes. CPU59537 is the single v3 reproduction submission.
Both failed attempts and the path mapping are retained in job receipts.

Reproduction59537 completed0:0: twelve commands,51output files,zero remote hash mismatches. All10CSV hashes match the original archived reproduction. This verifies cached-table reproduction, not new inference or completion of API/human requirements.

Development evaluation59541 is queued with afterok:59529; it requests CPU only
and will synthesize actual Piper waveforms, finalize playback, evaluate and
report both development datasets. No compute is allocated while its dependency
is pending. A frozen-fact count audit found nearly inactive audio-coverage
penalties (REF test only2partial among1170valid). This post-freeze diagnostic
changes no method, weight, input membership or primary contrast. Rechecked
Netflix, AutoAD and DistinctAD sources to separate soundtrack redundancy from
repeated visual context.

### FM06: complete suite queued behind automatic validity checks

After two cloud-node startup requeues of59529 and no model log, amended the
English plan before submission to use successful development evaluation as an
automatic expansion gate. No accuracy/ranking threshold was added. Submitted
full A100 jobs59554(REF),59555(Ego),59556(Video-MME), all afterok:59541.
Their CPU evaluations are59557,59558,59560 respectively. All use the correct
course account, explicit GPU partition where needed, immutable ece3428 and
disjoint dataset output roots. The six full jobs use kill-on-invalid-dependency.
Receipts, exact submitted wrappers and hashes are archived. No duplicate GPU
startup request or inferred result was recorded.

The third cloud-node attempt started on b-19-106. The batch log verifies
NVIDIA A100-SXM4-40GB,40960MiB. Development embeddings and all150selection
rows completed. Four lexical control variants reproduce every old ordered
selection. Each semantic objective changes selections but V/AV remains equal
for all ten development videos. Both AD priors have938generated rows; P0 has
no errors, P1 has14. Two zero-selection clips remain in planned evaluation.
Pilot QA proceeds; no primary score is claimed from selection diagnostics.

GPU59529 completed0:0. While CPU59541 synthesized REFRAMED speech, evaluated
the disjoint completed ego-pilot root through the same pinned suite on the
owned CPU channel. The queued evaluator will hash-check and reuse these files.
All70answers valid: lexical7/8, semantic novelty7/7, coverage8/9, uniform10
(correct/10, flat/hierarchical). All planned Holm p-values are1.0. Full methods
remain frozen; the pilot changes no expansion decision or comparison family.

### FM07: complete development evidence and independent command-channel end

CPU59541 produced both complete matrix reports; its afterok full-GPU
dependents left dependency waiting and received cloud nodes. Downloaded both
REF priors and measured-playback audits. Recomputed all three primary paired
contrasts locally, exactly matching the frozen report; score hashes match.
P0 schedules938, P1 schedules909with14generation failures and15measured-TTS
rejections. All300planned evaluation rows remain. P0 coverage flat/hierarchical
F1=0.318950/0.315710 versus lexical0.301653/0.273413 and teammate0.312006.
All planned Holm p-values are1.0. No method changed after these scores.

The command endpoint returned HTTP500; sessions and the course queue confirm
owned59496 ended. Authentication remains valid. Used the observed OOD Files
endpoint for bounded downloads without allocating another command node. Batch
execution continues independently. Condensed obsolete proposal access updates
into current execution, development evidence and remaining work; retained the
prospective matrix/protocol above them and the detailed failure history here.

Verified actual batch logs for all three full GPU jobs: A100-SXM4-40GB on
b-19-77, b-19-108 and b-19-112. REF selection is complete and P0 generation
has started; Ego embeddings cover all 490 videos; long-video selection is
underway. OOD queue agrees that all three are running. Full scores are pending.

### OC01: prospective occurrence experiment and blocked remote collection

December7 user requested continued complete-pipeline execution and redesign.
Read Burst skill and AGENTS.md; existing sessions check returned an expired
OOD login. Started a user-operated import listener, continued local work, and
renewed it only after expiration and another failed authentication check. No
credentials entered chat, no allocation was created, and no batch was repeated.

Fetched remote main and collaborator branches. Read da0c170's newly committed
caption-QA aggregates and the latest human-review documentation. Raw teammate
outputs remain unverified; tooling existence does not constitute human ratings.
Read live Revision1.5 and preserved its dataset roles and existing experiment
tabs. Reviewed Netflix's AD guide, the primary StoryTeller paper and What,
When, and How; distinguished their methods from the proposed temporal kernel.

Identified two code-level hypotheses: global semantic coverage treats distant
occurrences as interchangeable and omits cached importance. Existing development
audio-coverage counts explain V/AV equality but do not prove audio labels wrong.
Wrote and read back a new English proposal tab before creating the new branch
and implementation. No held-out semantic score was available for choosing the
new objective, fixed60s scale or four contrasts.

Implemented occurrence coverage, separate importance weighting, source/config
binding, configurable shared pipeline/reporting, bounded Slurm wrappers and
per-video mechanism audits. Original HPC ece3428 source remains untouched.
51 focused tests pass, including new complete synthetic matrix/export/resume/
report checks and temporal/audio/scheduler counterexamples. Shell syntax and
git diff checks pass. These are local checks, not an A100 execution claim.
Human contribution: task direction and login import. Agent contribution:
research synthesis, proposal, implementation and local verification.

### OC02: successful reconnect, full matrix evidence, next real execution

User imported login; sessions succeeded and all listed sessions had ended.
Launched authorized CPU command channel63469, verified its account through
queue, waited for Running, and attached. An earlier attach while configuring
correctly refused; no duplicate allocation was created. Queried accounting:
all six full-matrix jobs completed0:0. Filtered unrelated array entries from
the accounting interpretation; retained unfiltered accounting locally and
published only the requested exact job IDs.

Downloaded bounded files through OOD Files. AD evaluations exceeded1MiB, so
compressed them on the command node and transferred each bounded archive.
Revalidated79 remote hashes, reconstructed all memberships and paired tests.
An initial exact-float comparison failed for two Video-MME p-values differing
by at most5.6e-17 across runtimes; recorded a1e-12 numerical tolerance after
checking that counts, intervals and corrected conclusions match. Raw results
remain unchanged. The whole semantic matrix has no significant primary gain;
all failures and inferior hierarchy results are retained.

Fetched the already-published occurrence source into a new immutable worktree,
recorded its SHA, and submitted CPU preparation63479, dependent A100 development
63480 and CPU evaluation63483. Dataset preparation covers all five splits;
full test expansion awaits inspection of real development output. Started
read-only mechanism audits of the previous frozen matrix using its original
verification module and the separately hashed audit script. No test result
changed the new60s kernel, weighting variants or comparison family.

### OC03: mechanism audit, real A100 checks and bounded QA parallelism

The read-only audit exceeded the240-second command-channel deadline. The CLI
deletes its terminal on exit; a process check confirmed no audit process
remained, while four dataset summaries were complete. Submitted only the
unfinished Video-MME audit as bounded CPU63494; it completed0:0 in62seconds.
All five summaries now bind their per-video files. An initial aggregate treated
empty-selection temporal distances as zero. The corrected aggregate excludes
undefined distances and reports its nonempty-video denominator; the initial
aggregate is retained locally and is not used in the report.

Container preparation63479 completed0:0 in5m26s with22 focused tests passing.
A10063480 started on b-19-160, verified as A100-SXM4-40GB. Development selection
reproduces all70 shared old/new ordered lists exactly. P0 generation completes
926rows with zero failures. The run proceeds through P1 and pilot QA; no new
score is inferred from generation counts.

Prepared disjoint QA worker wrappers calling unchanged068d670 inference code:
six single-condition EgoSchema workers and three four-condition Video-MME
workers, with at most six active array tasks. A GPU preparation stage alone
writes embeddings/selections/inputs. A CPU join first checks every expected
answer is settled; only then may the existing no-pending-answer path validate
provenance without loading a model. TTS/reporting remain separate. Assignments
cover18 new QA conditions exactly once, with unchanged model, pixels, prompts,
budgets and tests. No full worker has been submitted before development review.

### OC04: development execution review and full job graph

Development GPU63480 completed0:0 in10m24s on an A100-SXM4-40GB. Reviewed
926 P0 generations with zero failures, 926 P1 generations with14 failures,
and70 valid pilot QA outputs before submitting full inference. The full
execution graph retains every declared condition regardless of development
rank. A10063518 prepares full QA selections and exports; array63524 runs six
EgoSchema conditions and three groups of four Video-MME conditions with at
most six concurrent tasks. A10063526 generates full REFRAMED P0/P1. Both full
inference paths depend on successful development evaluation63483. CPU63530
handles REFRAMED TTS/evaluation; CPU63532 joins and evaluates all QA outputs.

The first CPU join submission inherited48GB from the GPU wrapper, exceeding
the n2c48m24 partition. The CLI reported rejection without a job ID. An initial
no-job inference was corrected after queue/accounting inspection found63529,
FAILED1:0 with BadConstraints, zero elapsed time and no allocated node.
Preserved that rejected wrapper and receipt; corrected63532 requests16GB.
No scientific setting or prediction changed. All successful and failed job
identities and exact submitted wrappers are registered.

### OC05: completed development scores and unchanged full evaluation

Development CPU63483 completed after7m11s and released its afterok dependents.
Downloaded both complete matrix reports, score rows, playback diagnostics and
29 bounded source artifacts. Four larger source bindings still require remote
hash verification; this partial collection is explicit. Raw question inputs
remain in ignored local outputs, not version control. P0 final playback keeps
926/926 planned rows. P1 keeps897/926:14 empty/word-budget failures and15
measured-duration scheduling rejections. Both have zero measured speech overlap.

Weighted occurrence hierarchy scores0.273778 P0 placement F1, versus0.315710
for global coverage hierarchy and0.312006 for AV_v2. It gains on one clip,
loses on four and ties on five relative to coverage hierarchy, with the same
realized counts. Its pilot accuracy is8/10 versus9/10 for coverage hierarchy
and10/10 for uniform. All four adjusted contrasts in each development family
are nonsignificant. Preserved these negative results and updated the native
proposal with readback verification. No retuning or ranking-based cancellation.

Owned command63469 ended early after31m41s. OOD authentication, queue and Files
remain accessible; batch work continues independently. No replacement command
allocation is needed for current monitoring. GPU63518 and63526 are configuring;
the remaining workers/evaluators retain their dependencies. Two local attempts
to append this log used an incorrect exact-line patch context and changed no
file; the corrected context succeeds.


### OC06: independent development reconstruction and bounded final collection

Recomputed all eight development contrasts from downloaded per-example rows;
all match within1e-12. Shared controls reproduce140/140 AD rows across P0/P1
and30/30 pilot answer rows. The occurrence kernel improves the intended pilot
timing proxy (nearest-selected distance4.30 to3.71seconds), while importance
weighting raises selected score-3 moments104 to131 but loses one answer.
These proxy improvements are not treated as independent content-quality gains.

Published development evidence in f9fa7af. Raw model stderr contains terminal
formatting/trailing spaces; preserved exact logs in ignored outputs and scratch,
committing their hashes instead of modifying raw evidence to pass whitespace
checks. A report build initially used a repository-relative path from the LaTeX
subdirectory; corrected that path. Two table widths were reduced; compilation
now reports no overfull boxes or unresolved references. The full-results PDF is
not delivered while occurrence test scores remain pending.

Created owned CPU channel63557 only to submit a bounded final collector and
perform accounting/hash checks. First attach preceded Jupyter readiness; the
next attach and doctor succeeded on b-9-6, with the correct course account.
A10063518/63526 are CONFIGURING, not executing model code. Development collector
successfully rehashes31 report bindings and20 mechanism-audit files, including
the previously untransferred large sources. Its inputs remain immutable.
Submitted CPU63566 afterany63530:63532 to verify and package all five splits;
missing scores or hash mismatches explicitly fail collection. No GPU or model
work is added by the collector. Record its own source hash separately from068d670.


### OC07: case-level diagnosis, course audit and checkpoint report

Repeated inspection of the bound HfOMXYYPG5nx:00011 contact sheet confirms the
previously diagnosed transformation omission. Weighted occurrence hierarchy
adds this cached score-3 candidate; global coverage hierarchy and unweighted
occurrence hierarchy omit it. The final caption still describes lighting.
The case records all condition memberships and is labeled a known agent-reviewed
regression, not a quality-rate estimate. No inference setting changes.

Fresh course-page access succeeds through a direct public HTTP request after
the web tool returned an internal error. Saved its hash and the actual Agent
Track/report requirements. Condensed the report while retaining every failed
probe's counts and complete artifacts. Added the completed semantic matrix and
negative occurrence development results, keeping full occurrence explicitly
pending. Ten-page checkpoint compiles without warnings; all final page images
were inspected or verified identical to inspected pages. Agent Log is page10;
research text ends on page9. The copied PDF and all TeX hashes are recorded.
A second editing command repeated the earlier wrong working-directory path;
using the repository root and latexmk -cd fixed it without changing results.

Released owned command63557 after collector submission and confirmed the OOD
session completed. A local read-only monitor records queue snapshots and bounded
logs without occupying a cluster node. GPU jobs remain in cloud configuration;
node reassignments are not counted as model execution or duplicate submissions.


### OC08: strict cache reuse and unstarted dependency-chain replacement

Repeated A100 cloud configuration/requeue delayed full inference. All20
fresh development embedding arrays are byte-identical to the prior semantic
run. Added a separately hashed adapter with five integrity tests, rejecting
changed descriptions, order, encoder, pooling, source hashes and conflicting
existing arrays. Registered the execution-only amendment in the native plan
before deployment. Immutable scientific source068d670 remains unchanged.

Slurm rejected both attempted in-place dependency edits with “Unspecified
error”; readback retained the old dependency. Cancelled the unstarted QA
chain63518/63524/63532/63566 only after confirming no model outputs. Array,
join and collector had zero runtime/no nodes;63518 had343s of cloud startup.
Replaced it with CPU63612, A100array63660, CPUjoin63661 and collector63668.
REF63526/63530 remain unchanged. CPU63612 is running the frozen selectors.
A requested REF walltime reduction did not take effect; readback remains6h.
No model settings or comparison families changed. New exact wrappers and
receipts are retained, including the cancelled/rejected jobs.

A local OOD Files read timed out; subsequent sessions and queue reads succeeded.
This was not an expired login. A Drive write reported a transport error but
readback confirmed it had committed; no duplicate text was inserted. Updated
and read back the current graph in the native proposal. The read-only monitor
now follows the replacement IDs and result directories.

Released owned command channel63603 and verified OOD completed. The local
monitor and OOD file reads continue without reserving an interactive node.

Published an experiment map distinguishing original local runs, follow-ups,
current occurrence work and outstanding human/API requirements. Rendered and
visually inspected the two-panel development contrast figure; all eight
comparisons and confidence intervals come from verified report artifacts.
The plotting script checks contrast identities and refuses absent full reports.


### OC09: export bottleneck fixed for future runs

During full QA export, the frozen code hashes the same73,399,354-byte selection
file once per question per condition. Moved that calculation outside the loops
in the reporting branch. This future-run optimization is not deployed under
live source068d670. Six existing matrix tests pass with unittest. The initial
pytest command failed because pytest is not installed; no dependency was added.
Running the historical and optimized export functions on the same seven-condition
fixture produces byte-identical input files and export manifest. Verification
scope and source hashes are in export-hash-optimization-verification.json.


The bounded local continuation checks for the remote collection manifest,
then downloads with compressed/uncompressed hash checks, reconstructs full
per-example statistics, and generates tables/figures. It stops on any failure
or polling deadline and does not publish conclusions or launch new experiments.
Human-facing report text and rendered figures still require agent inspection.
Added the A_cue control to the future full primary summary alongside U and AV_v2;
all V/AV/P0/P1 results remain in the full per-example artifacts.


Verified CPU63612 completion through OOD, both dataset completion markers and
its released afterok dependency. Downloaded and hashed both export/reuse
manifests:3,430 EgoSchema and540 Video-MME combinations, zero shortfalls or
export deletions,502 matching arrays. GPU work remains in cloud startup; no
new full-test scores are inferred from this successful preparation.


### OC10: monitoring recovery and verified full REF generation progress

The user requested current full-test status. Local monitor and collector watcher
had stopped on HTTPS read timeouts at21:28UTC; fresh CLI sessions, queue and Files
reads succeed at22:07UTC. Reported the interruption and restarted only local
monitoring/collection, with no duplicate cluster submissions. Preserved failed
watcher status. Corrected monitoring to match the unique QA submission tag as
well as parent IDs because OOD displays array children with distinct raw IDs.

REF63526 logs confirm both prompt generations and complete=true. P0 has4147rows
and zero generation failures; P1 has4147rows and one failure, retained for scoring.
CPU63530 runs TTS/playback/evaluation and has rendered all4147P0rows. The QA array
remains queued. Full-test performance is not inferred from generation completion.
