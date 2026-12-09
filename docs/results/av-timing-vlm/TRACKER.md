# Project tracker: making AV beat audio-only

Plain-English view of everything on the list. The detailed run-by-run record is
[MATRIX.md](MATRIX.md); each line here points to its matrix IDs.

**Legend:** ✅ done · 🔄 in progress · ⏳ waiting on something · ⬜ not started · ⏸️ on hold · ❌ failed / dropped

**Report due:** Dec 22 · **Last updated:** Dec 9

---

## Where we stand

- **Best so far:** branch `rishabh/soundtrack-residual`, tagged `sr-best-20261209` (on GitHub). Left untouched.
- **Working branch:** `rishabh/av-timing-vlm-sweep`.
- **Current step:** Stage 0, setup.

---

## The big picture (5 steps)

| # | Step | What it answers | Status |
|---|---|---|---|
| 0 | Setup: bigger tuning set + fresh test set | Gives us enough clips to trust a 0.03 difference | 🔄 |
| 1 | Try timing settings and a new AV (CPU) | Does moving *when* inside a pause we narrate help? Can AV beat A_cue? | ⬜ |
| 2 | Run several VLMs on the winners (GPU) | Does a bigger or different model write better descriptions? | ⬜ |
| 3 | Video-MME question answering | Do better picks or models help long-video QA? (for interest only) | ⬜ |
| 4 | EgoSchema captions | Which model captions best? | ⏸️ on hold |
| 5 | Compare everything and write up | Final tables for the report | ⬜ |

---

## Step 0: Setup

- ✅ Tag our best branch and push the tag
- ✅ Create the working branch and the run matrix
- ✅ Bring in main's HPC setup fixes (S0.1); all 659 unit tests pass
- ✅ Pick the tuning clips: **84** REFRAMED validation clips (2 lack AD or subtitles), 202 min (S0.2)
- ✅ Pick the fresh test clips (test-v2): the **61** unused REFRAMED test clips, 155 min (S0.3). Both in `configs/reframed_sweep_splits.json`
- ⬜ Download the new VLMs (Qwen3-VL-8B, Qwen3-VL-30B-A3B, InternVL3.5-8B) on Burst
- ⬜ Compute audio/visual features for the tuning clips on Burst (S0.4)
- ⬜ Compute features for the test-v2 clips on Burst (S0.5)
- ⬜ Check that the 10 dev clips still give the old numbers (S0.6)

## Step 1: Timing and the new AV (tuning clips only)

- ⬜ A_cue with 23 timing settings (A1)
- ⬜ AV_v2 with 23 timing settings (A2), plus a weight search (A3)
- ⬜ New "pause-first" AV: audio picks the pause, vision picks the moment inside it (A4, A5)
- ⬜ Freeze the winners, at most 2 per selector (A6)

## Step 2: Models on the fresh test set

- ⬜ Score the frozen picks once, with no model (B0): **this is the main result**
- ⬜ Dev smoke test of all 4 models on U / A_cue / AV_v2 (10 dev clips)
- ⬜ Qwen2.5-VL-7B, our current model (B1)
- ⬜ Qwen3-VL-8B (B2)
- ⬜ Qwen3-VL-30B-A3B, needs 2 GPUs (B3)
- ⬜ InternVL3.5-8B, a non-Qwen model (B4)
- ⬜ Qwen2.5-Omni-7B, hears the audio directly; optional (B5)

## Step 3: Video-MME QA (12 long videos, 36 questions)

- ⬜ Qwen2.5-VL-7B (C1) · ⬜ Qwen3-VL-8B (C2) · ⬜ Qwen3-VL-30B (C3) · ⬜ InternVL3.5-8B (C4) · ⬜ Omni (C5)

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

## Notes and blockers

- REFRAMED validation and test each cover only **10 movies**. The tuning clips share movies with the dev clips, and test-v2 shares movies with the frozen 30 (different clips). Results generalize across clips, not across new movies.

- Burst login is yours: run `./burst --profile cv auth-web` in `~/NYU-burst-OOD-connect-for-agents` when a step needs the cluster.
- GPU jobs waiting in the queue have been cancelled on the hour; resubmit if one hasn't started by then.
