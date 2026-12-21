"""Why do the audio-visual selectors not beat the audio-cue selector (A_cue) by more, and what might?

Part A (frozen test, read-only, descriptive): per selector, the silent gap available at each pick,
hit rate by gap length, offset from the preceding speech end, and agreement with A_cue picks; the same
for the human AD starts. Reads the existing selections; selects nothing.

Part B (dev only, exploratory): selector-only F1 of candidate fixes on the 10 dev clips.
  - AV_sr_flat + w * GF            (add the gap-fit reward A_cue and AV_v2 have and AV_sr lacks)
  - A_cue + lam * SRinfo           (A_cue's candidates, placements and score, plus I(1 - R) + w_d D)
  - AV_v2 + lam * SRinfo           (same on top of AV_v2)
w = 0 / lam = 0 reproduce the frozen selectors, which checks the harness. The test set is not touched
by Part B: it was used once, frozen, on 2026-12-04.

Run from the repo root in the HPC env, e.g.
  python docs/results/soundtrack-residual/analysis/av_vs_audio_diagnostics.py \
    --test-exp $SR_ROOT/outputs/experiments/reframed_test_soundtrack_residual_v1 \
    --dev-config configs/experiments/reframed_dev_soundtrack_residual.toml --out $SR_ROOT/reports/av_vs_audio.json
with PYRO_CACHE pointing at the dev bridge for Part B (the test experiment's resolved config is used for Part A).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.evaluation.metrics import match_timestamps, temporal_precision_recall_f1  # noqa: E402
from src.experiments.config import get, load_config  # noqa: E402
from src.experiments.data import k_for, load_context, load_records  # noqa: E402
from src.experiments.io import latest_by_key, read_jsonl  # noqa: E402
from src.generation.prompts import word_limit_for_gap  # noqa: E402
from src.selection import soundtrack_residual as sr, two_stage  # noqa: E402
from src.selection.registry import PRESETS, resolve_spec, run_selector  # noqa: E402
from src.utils.audio_features import available_gap  # noqa: E402

GAP_BUCKETS = [(0, 3), (3, 6), (6, 12), (12, 10**9)]  # words that fit at the pick (floor(gap * 3))


def bucket(words: int) -> str:
    for lo, hi in GAP_BUCKETS:
        if lo <= words < hi:
            return f"{lo}-{hi - 1}" if hi < 10**9 else f">={lo}"
    return "?"


def since_speech_end(t: float, speech) -> float | None:
    """Seconds since the last speech segment ended (None if inside speech or no speech before t)."""
    last = None
    for s, e in sorted(speech):
        if s <= t < e:
            return None
        if e <= t:
            last = e
    return None if last is None else t - last


def part_a(test_exp: Path, tol: float) -> dict:
    cfg = json.loads((test_exp / "config.resolved.json").read_text())
    records = {r.video_id: r for r in load_records(cfg)}
    rows_by_sel = {}
    for path in sorted((test_exp / "selections").glob("*.jsonl")):
        name = path.stem.rsplit("-", 1)[0]
        rows_by_sel[name] = latest_by_key(read_jsonl(path), "video_id")
    ctx = {}
    for vid, rec in records.items():
        c, _ = load_context(rec, cfg, need_visual=False)
        speech = [tuple(s) for s in c.audio_features["speech"]] if c.audio_features else []
        ctx[vid] = (c.duration, speech, c.ground_truth or [])

    gt_stats = defaultdict(int)
    gt_words, gt_since = [], []
    for vid, (dur, speech, gt) in ctx.items():
        for t in gt:
            w = word_limit_for_gap(available_gap(t, speech, dur))
            gt_stats[bucket(w)] += 1
            gt_stats["in_speech"] += int(w == 0 and available_gap(t, speech, dur) == 0)
            gt_words.append(w)
            s = since_speech_end(t, speech)
            if s is not None:
                gt_since.append(s)
    out = {"gt": {"n": len(gt_words), "by_words_bucket": dict(gt_stats),
                  "median_words": statistics.median(gt_words) if gt_words else None,
                  "median_seconds_since_speech_end": statistics.median(gt_since) if gt_since else None,
                  "share_within_2s_of_speech_end": (sum(1 for s in gt_since if s <= 2) / len(gt_since)) if gt_since else None},
           "selectors": {}}

    acue_times = {vid: r["times"] for vid, r in rows_by_sel.get("A", rows_by_sel.get("A_cue", {})).items()}
    for name, rows in rows_by_sel.items():
        picks = hits = 0
        words_all, since_all = [], []
        by_bucket = defaultdict(lambda: [0, 0])
        agree = agree_n = 0
        f1s = []
        for vid, row in rows.items():
            if row.get("status") not in ("ok", "ok_degraded") or vid not in ctx:
                continue
            dur, speech, gt = ctx[vid]
            times = row["times"]
            f1s.append(temporal_precision_recall_f1(times, gt, tol)["f1"])
            matched = {m.prediction_index for m in match_timestamps(times, gt, tol)}
            for i, t in enumerate(times):
                w = word_limit_for_gap(available_gap(t, speech, dur))
                b = bucket(w)
                by_bucket[b][0] += 1
                by_bucket[b][1] += int(i in matched)
                picks += 1
                hits += int(i in matched)
                words_all.append(w)
                s = since_speech_end(t, speech)
                if s is not None:
                    since_all.append(s)
            if name not in ("A", "A_cue") and vid in acue_times:
                a = acue_times[vid]
                agree += sum(1 for t in times if any(abs(t - x) <= tol for x in a))
                agree_n += len(times)
        out["selectors"][name] = {
            "videos": len(f1s), "macro_f1": sum(f1s) / len(f1s) if f1s else None,
            "picks": picks, "precision_pooled": hits / picks if picks else None,
            "median_words_at_pick": statistics.median(words_all) if words_all else None,
            "share_picks_ge12_words": sum(1 for w in words_all if w >= 12) / len(words_all) if words_all else None,
            "median_seconds_since_speech_end": statistics.median(since_all) if since_all else None,
            "share_within_2s_of_speech_end": sum(1 for s in since_all if s <= 2) / len(since_all) if since_all else None,
            "by_words_bucket": {b: {"picks": n, "hits": h, "precision": h / n if n else None} for b, (n, h) in sorted(by_bucket.items())},
            "share_within_tol_of_A_cue_pick": agree / agree_n if agree_n else None,
        }
    return out


def sr_info_at(times, bundle_v, sr_cfg, bank, audio_cues):
    import bisect
    import numpy as np

    probs = sr.concept_probabilities(bundle_v.embeddings, bank, float(sr_cfg["logit_scale"]))

    def probs_at(t):
        i = bisect.bisect_left(bundle_v.frame_times, t)
        near = [j for j in (i - 1, i) if 0 <= j < len(bundle_v.frame_times)]
        return probs[min(near, key=lambda j: abs(bundle_v.frame_times[j] - t))]

    labels = {s for c in sr_cfg["concepts"] for s in c["sounds"]}
    tracks = sr.audio_tracks(audio_cues, labels)
    return [sr.info_score("AV_sr", sr.score_terms("AV_sr", t, bundle_v, sr_cfg, probs_at, tracks), sr_cfg) for t in times]


def part_b(dev_config: str, tol: float) -> dict:
    cfg = load_config(dev_config)
    if get(cfg, "dataset.split") != "validation":
        raise SystemExit("Part B runs on the dev (validation) split only")
    records = load_records(cfg)
    sr_cfg = sr.load_config()
    bank = sr.load_bank(os.environ["SR_CONCEPT_BANK"], sr_cfg)
    acue_opts = copy.deepcopy(PRESETS["A_cue"])
    acue_opts.setdefault("weights", {}).update({"gf": 0.5, "nse": 0.5, "sc": 0.5})  # as in the frozen configs
    variants = {}
    for w in (0.0, 0.25, 0.5, 1.0):
        variants[f"AV_sr_flat+{w}GF"] = ("sr_gf", w)
    for lam in (0.0, 0.25, 0.5, 1.0):
        variants[f"A_cue+{lam}SR"] = ("two_stage", acue_opts, lam, False)
        variants[f"AV_v2+{lam}SR"] = ("two_stage", PRESETS["AV_v2"], lam, True)
    f1 = defaultdict(list)
    per_video = defaultdict(dict)
    for rec in records:
        ctx, _ = load_context(rec, cfg, need_visual=True)
        if not ctx.duration or ctx.ground_truth is None:
            continue
        k = k_for(rec, ctx.duration, cfg)
        gt = ctx.ground_truth
        bundle_v = ctx.bundle(use_visual=True)
        bundle_a = ctx.bundle(use_visual=False)
        for name, v in variants.items():
            if v[0] == "sr_gf":
                cands, _ = sr.generate("AV_sr", bundle_v, sr_cfg, bank, ctx.audio_cues)
                for c in cands:
                    c.score += v[1] * min(1.0, c.components["sr"]["words"] / 12)
                chosen = two_stage.greedy_select(cands, k, bundle_v, sr._two_stage_cfg("AV_sr", sr_cfg))
            else:
                _, opts, lam, visual = v
                tcfg = two_stage.merge_config(opts)
                bundle = bundle_v if visual else bundle_a
                cands, diag = two_stage.generate_candidates(bundle, tcfg)
                if lam:
                    for c, info in zip(cands, sr_info_at([c.time for c in cands], bundle_v, sr_cfg, bank, ctx.audio_cues)):
                        c.score += lam * info
                chosen = two_stage.greedy_select(cands, k, bundle, tcfg)
            times = [c.time for c in chosen]
            s = temporal_precision_recall_f1(times, gt, tol)["f1"]
            f1[name].append(s)
            per_video[name][rec.video_id] = round(s, 4)
        # Reference: the registered selectors on the same contexts.
        for ref in ("A_cue", "AV_v2"):
            spec = {"name": ref, "base": ref, **({"options": {"weights": {"gf": 0.5, "nse": 0.5, "sc": 0.5}}} if ref == "A_cue" else {})}
            sel = run_selector(spec, ctx, k)
            s = temporal_precision_recall_f1(sel.times, gt, tol)["f1"]
            f1[f"ref:{ref}"].append(s)
            per_video[f"ref:{ref}"][rec.video_id] = round(s, 4)
    return {"videos": len(next(iter(f1.values()))) if f1 else 0,
            "macro_f1": {k: round(sum(v) / len(v), 4) for k, v in f1.items()},
            "per_video": per_video}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-exp", type=Path)
    ap.add_argument("--dev-config")
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {}
    if args.test_exp:
        out["part_a_test"] = part_a(args.test_exp, args.tol)
    if args.dev_config:
        out["part_b_dev"] = part_b(args.dev_config, args.tol)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v["macro_f1"] if k == "part_b_dev" else {s: round(x["macro_f1"], 4) for s, x in v["selectors"].items()})
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
