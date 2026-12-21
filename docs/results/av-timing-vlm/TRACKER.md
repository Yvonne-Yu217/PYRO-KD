# Project tracker: making AV beat audio-only

Plain-English view of everything on the list. The detailed run-by-run record is
[MATRIX.md](MATRIX.md); each line here points to its matrix IDs.

**Legend:** ✅ done · 🔄 in progress · ⏳ waiting on something · ⬜ not started · ⏸️ on hold · ❌ failed / dropped

**Report due:** Dec 22 · **Last updated:** Dec 9, night (jobs running on Burst)

---

## Where we stand

- **Best so far:** branch `rishabh/soundtrack-residual`, tagged `sr-best-20261209` (on GitHub). Left untouched.
- **Working branch:** `rishabh/av-timing-vlm-sweep`.
- **Current step:** Stage 0, setup.

---

## The big picture (5 steps)

| # | Step | What it answers | Status |
|---|---|---|---|
| 0 | Setup: bigger tuning set + fresh test sets (REFRAMED, MTG-AD, Video-MME) | Enough clips and movies to trust a 0.03 difference | ✅ |
| 1 | Try timing settings and a new AV (CPU) | Does moving *when* inside a pause we narrate help? Can AV beat A_cue? | ✅ |
| 2 | Run several VLMs on the winners (GPU) | Does a bigger or different model write better descriptions? | 🔄 |
| 3 | Video-MME question answering | Do better picks or models help long-video QA? (for interest only) | 🔄 |
| 4 | EgoSchema captions | Which model captions best? | ⏸️ on hold |
| 5 | Compare everything and write up | Final tables for the report | ⬜ |

---

## Step 0: Setup

- ✅ Tag our best branch and push the tag
- ✅ Create the working branch and the run matrix
- ✅ Bring in main's HPC setup fixes (S0.1); all 659 unit tests pass
- ✅ Pick the tuning clips: **84** REFRAMED validation clips (2 lack AD or subtitles), 202 min (S0.2)
- ✅ Pick the fresh test clips (test-v2): the **61** unused REFRAMED test clips, 155 min (S0.3). Both in `configs/reframed_sweep_splits.json`
- ✅ Expand the data, all decided before any tuning (Dec 9):
  - REFRAMED tuning: 84 validation + 186 train clips (93 movies)
  - REFRAMED tests: official test-v2 (61 clips) + **Test B** (186 clips from 93 other train movies)
  - MTG-AD: 100 tuning videos + all 101 test videos
  - Video-MME: 12 long videos + **42 medium videos** (126 questions)
- 🔄 Download the new VLMs (Qwen3-VL-8B, Qwen3-VL-30B-A3B, InternVL3.5-8B) on Burst
- 🔄 Compute audio/visual features for all tuning clips on Burst (S0.4), 6 jobs
- 🔄 Compute features for all test clips on Burst (S0.5), 6 jobs
- ✅ Check that the 10 dev clips still give the old numbers (S0.6): A_cue 0.505, AV_v2 0.518 reproduced
- ✅ Download the 42 medium Video-MME videos (2.6 GB)
- ✅ Cache Video-MME medium features (42/42 videos)

## Step 1: Timing and the new AV (tuning clips only)

- ✅ Timing code written and tested (moves a pick inside its pause; selection unchanged)
- ✅ A_cue, AV_v2 and pause-first AV with 23 timing settings (A1, A2, A4)
  - ✅ MTG-AD (93 videos): **a 1-second delay helps every selector by about +0.02**; AV_v2 still beats A_cue by 0.034; the pause-first visual bonus hurts
  - ✅ REFRAMED train tuning (183 clips, 92 movies): small gains (A_cue +0.012 with a wider snap window, AV_v2 +0.009 with a 1 s delay, not significant); AV_v2 still beats A_cue by 0.02
  - ✅ REFRAMED validation tuning (83 clips, 10 movies): 1 s delay best again; here AV_v2 ≈ A_cue
  - ✅ **Pooled verdict: a 1-second delay (T11) is best for every selector, +0.01 to +0.03 F1 on both datasets**
  - ✅ AV_v2 weight search (A3): the current weights are already best; no change
- ⬜ AV_v2 with 23 timing settings (A2), plus a weight search (A3)
- ✅ New "pause-first" AV (A4): never beats AV_v2, at best ties A_cue; extra bonus (A5) dropped
- ✅ Frozen (tag `sweep-frozen-v1`): U, O, A_cue and AV_v2 at current and 1 s delay, pause-first AV at 1 s delay

## Step 2: Models on the fresh test set

- ✅ Score the frozen picks once, with no model (B0): **this is the main result**
  - ✅ REFRAMED test-v2 (61 clips): **the 1-second delay helps both A_cue (+0.023) and AV_v2 (+0.019), with CIs above zero**; but AV_v2 and A_cue tie at 0.477 (main contrast +0.000)
  - ✅ MTG-AD test (99 videos): **AV_v2 beats A_cue by +0.034 (significant)**; the 1 s delay helps A_cue by +0.025 (significant) and AV_v2 by +0.011; pause-first AV is worse (−0.021)
  - ✅ Test B (174 clips, 90 movies): AV_v2 beats A_cue by +0.016 (borderline); 1 s delay +0.01 for both; pause-first AV worse (−0.031)
  - 📌 **Overall: the 1-second delay helps on all three test sets; AV_v2 is at least as good as A_cue everywhere and clearly better on MTG-AD; pause-first AV does not work**
  - 🔧 Bug found and fixed: pause-first AV ran without its visual input on the test sets; rerun in full on fixed code (other results reproduced exactly). With vision, pause-first AV is slightly worse than A_cue on test-v2 (0.463 vs 0.477)
- 🔄 Dev smoke test of all 4 models on U / A_cue / AV_v2 (10 dev clips): ✅ Qwen2.5, ✅ Qwen3-8B, ✅ InternVL, ✅ Qwen3-30B (U 0.208, A_cue 0.468, AV_v2 0.468)
- 🔄 Qwen2.5-VL-7B, our current model (B1): test-v2 done, MTG-AD done (AV beats audio-only: 0.460 vs 0.426), Test B done (AV 0.430 vs 0.417)
  - ⚠️ **Trade-off found:** with real captions, the 1 s delay is slightly *worse* (A_cue 0.429 vs 0.439) because it leaves less time before the next dialogue, so the model overruns the word limit more often (24 → 43 over-budget). Picks are better placed, but captions must be shorter
- ✅ Qwen3-VL-8B (B2): test-v2 done: **AV 0.472 vs audio-only 0.476, a tie** (as in B0); this model stays within the word limit much better, so the 1 s delay helps here (+0.02). MTG-AD done: **AV 0.467 vs audio-only 0.435, AV wins again** (+0.033, same size as with Qwen2.5). Test B done: AV 0.431 vs 0.419
- ✅ Qwen3-VL-30B-A3B, needs 2 GPUs (B3): smoke test passed; test-v2 done: **tie** (AV 0.422 vs 0.415 at T11, 0.433 vs 0.434 at T00; long captions, so the 1 s delay hurts it); MTG-AD done: **AV 0.435 vs audio-only 0.411, AV wins again**; Test B done: AV 0.412 vs 0.398, not significant (job timed out during pause-first AV, which is not scored)
- 🔄 InternVL3.5-8B, a non-Qwen model (B4): test-v2 done: **AV 0.438 vs audio-only 0.433, a tie**; it overruns the word limit often (87 vs Qwen3's 21), so all scores are lower. MTG-AD done: **AV 0.461 vs audio-only 0.429**; Test B done: AV 0.416 vs 0.401
- ⬜ Qwen2.5-Omni-7B, hears the audio directly; optional (B5)

## Step 3: Video-MME QA (12 long videos / 36 questions + 42 medium videos / 126 questions)

- ✅ Long videos recached with the same pipeline as everything else
- ✅ Qwen3-VL-8B (C2), 162 questions, no errors: **uniform 0.685 is best; AV_v2 0.654 and A_cue 0.660 tie; V_local 0.623 worst** (gaps are 1–5 questions, not significant). For QA, spreading frames evenly beats picking speech gaps
- ✅ Qwen2.5-VL-7B (C1), 162 questions, no errors: uniform 0.611, A_cue 0.586, AV_v2 0.556 (within noise). Same story as C2: for QA, even spreading beats picking speech gaps
- ⚠️ Qwen3-VL-30B (C3): ran, but **not comparable**: long videos run out of memory and it answers "B. Seven." instead of "B", which the strict scorer counts as wrong
- ❌ InternVL3.5-8B (C4): runs out of GPU memory on long inputs (each frame costs it ~4× the tokens); dropped · ⬜ Omni (C5)

## Step 4: EgoSchema captions ⏸️

- ✅ Qwen2.5-VL-7B already done earlier (captions U 0.602 / V_local 0.600)
- ⏸️ Qwen3-VL-8B · ⏸️ Qwen3-VL-30B · ⏸️ InternVL3.5-8B

## Step 5: Compare and write up

- ⬜ Does new AV beat A_cue on the fresh test? Does better timing help? (E1)
- ⬜ Model comparison table (E2)
- ⬜ Video-MME table (E3)
- ⬜ Report section and Agent Log (E4)

---

## Results so far (filled in as runs finish)

| What | Number | Where from |
|---|---|---|
| Frozen test, AV_v2 timing F1 | 0.517 | soundtrack-residual RUN_LOG (Dec 4) |
| Frozen test, A_cue timing F1 | 0.485 | same |
| Frozen test, AV_sr_flat timing F1 | 0.465 | same |
| Video-MME QA, Qwen3-8B, 162 q: U / A_cue_T11 / AV_v2_T11 | 0.685 / 0.660 / 0.654 | C2 (Dec 10) |
| MTG-AD generated F1, AV_v2_T11 vs A_cue_T11: Qwen2.5 / Qwen3-8B / InternVL | 0.460 vs 0.426 / 0.467 vs 0.435 / 0.461 vs 0.429 | B1, B2, B4 (Dec 10) |
| Video-MME QA, Qwen2.5-7B, 162 q: U / A_cue_T11 / AV_v2_T11 | 0.611 / 0.586 / 0.556 | C1 (Dec 10) |
| Test B generated F1, AV_v2_T11 vs A_cue_T11: Qwen2.5 / Qwen3-8B / InternVL | 0.430 vs 0.417 / 0.431 vs 0.419 / 0.416 vs 0.401 | B1, B2, B4 (Dec 10–11) |

## Notes and blockers

- REFRAMED validation and test cover only 10 movies each, so we added train movies: 93 for tuning, 93 others for Test B. Test B is ours, not the official test; report it separately.
- Shared /scratch is 96% full (3.4 TB free); our new data is ~100 GB of models plus caches.

- Burst login is yours: run `./burst --profile cv auth-web` in `~/NYU-burst-OOD-connect-for-agents` when a step needs the cluster.
- GPU jobs waiting in the queue have been cancelled on the hour; resubmit if one hasn't started by then.

## After the presentation (follow-ups, not scheduled)

- ⬜ **Caption quality:** our metrics score where captions go, not how good they are (the text-similarity scores barely move even for the oracle). Options: blind human rating vs human AD, an LLM judge checked against it, richer model input. Details in MATRIX
- ✅ **Where AV and audio-only pick differently** (done Dec 20, [results](analysis/README.md)): the gain really comes from vision; both pick the same pauses but speak at different times inside long ones, and that is also the main thing both get wrong. Original idea: per clip, which picks differ and which land nearer the human AD; and for the oracle moments both miss, whether they sit inside the gaps we consider (fixable by better scoring) or outside them (needs better candidate gaps). Analysis only, no GPU. Details in MATRIX
