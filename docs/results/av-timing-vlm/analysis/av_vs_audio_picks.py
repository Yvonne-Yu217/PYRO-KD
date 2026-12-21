"""Where do AV_v2 and A_cue pick different moments, and why do both miss human AD starts?

Post-hoc and exploratory (Dec 20, after the test results were known). Nothing here is used for tuning.

test  Frozen T11 picks of one Stage B test run, read-only:
      - picks shared by the two selectors and picks unique to each, with hit rates;
      - the F1 gap by clip type (terciles of speech share, shot-cut rate, human AD rate);
      - every human AD start (and every oracle pick) that neither selector matched, by cause.
tune  Stage A tuning videos only: which of AV_v2's differences from A_cue (the visual terms or the
      headroom penalty) gives its F1 gain.

  PYRO_CACHE=<bridge> python docs/results/av-timing-vlm/analysis/av_vs_audio_picks.py test \
    --config configs/experiments/sweep_test_mtg.toml --exp $SR_ROOT/outputs/experiments/sweep_test_mtg_v2 --out x.json
  PYRO_CACHE=<bridge> python .../av_vs_audio_picks.py tune --config configs/experiments/sweep_tune_mtg.toml --out y.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import random
import sys

_repo = os.environ.get("PYRO_REPO")
sys.path.insert(0, _repo if _repo else str(Path(__file__).resolve().parents[4]))

from src.evaluation.metrics import match_timestamps, temporal_precision_recall_f1  # noqa: E402
from src.evaluation.significance import wilcoxon_signed_rank  # noqa: E402
from src.experiments.config import load_config  # noqa: E402
from src.experiments.data import clear_context_cache, k_for, load_context, load_records  # noqa: E402
from src.experiments.io import latest_by_key, read_jsonl  # noqa: E402
from src.selection import two_stage  # noqa: E402
from src.selection.registry import resolve_spec, run_selector  # noqa: E402
from src.selection.retime import containing_gap  # noqa: E402

AV, AC = "AV_v2_T11", "A_cue_T11"
TOL = 2.0
SAME = 0.5  # picks of the two selectors this close are the same pick
DELAY = {"mode": "delay", "seconds": 1}
GF = {"gf": 0.5, "nse": 0.5, "sc": 0.5}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def clustered(rows: list[tuple[str, float, float]], resamples=10000, seed=0) -> dict:
    """rows = (cluster, numerator, denominator); ratio of sums with a cluster bootstrap CI."""
    by = defaultdict(lambda: [0.0, 0.0])
    for g, n, d in rows:
        by[g][0] += n
        by[g][1] += d
    keys = sorted(by)
    tot = sum(v[1] for v in by.values())
    if not tot:
        return {"value": None, "n": 0}
    rng, stats = random.Random(seed), []
    for _ in range(resamples):
        s = [by[g] for g in (rng.choice(keys) for _ in keys)]
        d = sum(x[1] for x in s)
        if d:
            stats.append(sum(x[0] for x in s) / d)
    stats.sort()
    return {"value": sum(v[0] for v in by.values()) / tot, "n": tot, "clusters": len(keys),
            "ci": [stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]]}


def rate_diff(a_rows, b_rows, resamples=10000, seed=0) -> dict:
    """Difference of two pooled rates, resampling clusters jointly."""
    by = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for i, rows in ((0, a_rows), (2, b_rows)):
        for g, n, d in rows:
            by[g][i] += n
            by[g][i + 1] += d
    keys = sorted(by)
    rng, stats = random.Random(seed), []

    def diff(vals):
        t = [sum(v[i] for v in vals) for i in range(4)]
        return t[0] / t[1] - t[2] / t[3] if t[1] and t[3] else None
    for _ in range(resamples):
        d = diff([by[g] for g in (rng.choice(keys) for _ in keys)])
        if d is not None:
            stats.append(d)
    stats.sort()
    return {"value": diff(list(by.values())),
            "ci": [stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]] if stats else None}


def within(t, xs, tol=TOL):
    return any(abs(t - x) <= tol for x in xs)


def miss_cause(t, speech, gaps, feas, pool, picks) -> str:
    """Why a human AD start was matched by neither selector. Checked in this order."""
    if not any(s - TOL <= t <= e + TOL for s, e in feas):
        if any(s <= t < e for s, e in speech):
            return "no_usable_gap_inside_speech"
        return "no_usable_gap_short_pause"
    if not within(t, pool):
        return "no_candidate_nearby"
    if within(t, picks):
        return "pick_nearby_used_by_another_ad"
    gap = containing_gap(t, gaps)
    if gap and any(gap[0] - 1e-6 <= p <= gap[1] + 1e-6 for p in picks):
        return "pause_picked_but_at_another_time"
    return "pause_not_picked"


def run_test(args) -> dict:
    cfg = load_config(Path(args.config))
    records = {r.video_id: r for r in load_records(cfg)}
    sel = {}
    for path in (args.exp / "selections").glob("*.jsonl"):
        sel[path.stem.rsplit("-", 1)[0]] = latest_by_key(read_jsonl(path), "video_id")
    official = json.loads((args.exp / "eval" / "selection_metrics.json").read_text())
    common = official["common_video_ids"]
    off_f1 = {n: {v["video_id"]: v["f1"] for v in r["videos"]} for n, r in official["runs"].items()}
    tcfg = {n: two_stage.merge_config(resolve_spec({"name": b, "base": b, "options": {"weights": GF}})["options"])
            for n, b in ((AV, "AV_v2"), (AC, "A_cue"))}
    hits = defaultdict(list)       # (selector, kind) -> cluster rows
    src_rows, where = defaultdict(list), Counter()
    clips, cause, cause_o, tally = [], Counter(), Counter(), Counter()
    for vid in common:
        rec = records[vid]
        ctx, _ = load_context(rec, cfg, need_visual=True)
        gt, g = ctx.ground_truth or [], rec.group or vid
        speech = [tuple(s) for s in ctx.audio_features["speech"]]
        bv, ba = ctx.bundle(use_visual=True), ctx.bundle(use_visual=False)
        gaps = bv.gaps or []
        feas = two_stage.feasible_intervals(bv, 3)
        picks = {n: sel[n][vid]["times"] for n in (AV, AC)}
        matched = {}
        for n in (AV, AC):
            m = match_timestamps(picks[n], gt, TOL)
            matched[n] = ({x.prediction_index for x in m}, {x.ground_truth_index for x in m})
            f1 = temporal_precision_recall_f1(picks[n], gt, TOL)["f1"]
            if abs(f1 - off_f1[n][vid]) > 1e-9:
                raise SystemExit(f"{vid} {n}: F1 {f1} != official {off_f1[n][vid]}")
        pair = match_timestamps(picks[AV], picks[AC], SAME)
        shared = {AV: {m.prediction_index for m in pair}, AC: {m.ground_truth_index for m in pair}}
        tally["picks_av"] += len(picks[AV])
        tally["picks_ac"] += len(picks[AC])
        tally["shared"] += len(pair)
        for n, other in ((AV, AC), (AC, AV)):
            by_time = {round(d["time"], 3): d for d in sel[n][vid].get("details", [])}
            for i, t in enumerate(picks[n]):
                kind = "shared" if i in shared[n] else "unique"
                hit = float(i in matched[n][0])
                hits[n, kind].append((g, hit, 1))
                d = by_time.get(round(t, 3), {})
                if kind == "unique":
                    src_rows[n, d.get("source", "?")].append((g, hit, 1))
                    gap = containing_gap(t, gaps)
                    same_gap = gap and any(gap[0] - 1e-6 <= x <= gap[1] + 1e-6 for x in picks[other])
                    where[n, "same_pause_other_time" if same_gap else "different_pause"] += 1
                    length = gap[1] - gap[0] if gap else 0.0
                    hits[n, "gap<4s" if length < 4 else "gap4-10s" if length < 10 else "gap>=10s"].append((g, hit, 1))
        pool = set()
        for n, b in ((AV, bv), (AC, ba)):
            c, _ = two_stage.generate_candidates(b, tcfg[n])
            pool |= {x.time for x in c}
        pool |= set(picks[AV]) | set(picks[AC])
        pool = sorted(pool)
        both = matched[AV][1] | matched[AC][1]
        allp = picks[AV] + picks[AC]
        for j, t in enumerate(gt):
            tally["gt"] += 1
            tally["gt_hit_av"] += j in matched[AV][1]
            tally["gt_hit_ac"] += j in matched[AC][1]
            tally["gt_hit_both"] += j in matched[AV][1] and j in matched[AC][1]
            if j not in both:
                cause[miss_cause(t, speech, gaps, feas, pool, allp)] += 1
        for t in sel["O"][vid]["times"]:
            tally["oracle"] += 1
            if within(t, [gt[j] for j in both], 1e-6):
                tally["oracle_hit"] += 1
            else:
                cause_o[miss_cause(t, speech, gaps, feas, pool, allp)] += 1
        # Optimistic ceiling: best F1 for K picks if the score chose perfectly among existing candidates.
        k = len(picks[AV])
        tp = min(k, len(match_timestamps(pool, gt, TOL)))
        dur = ctx.duration
        clips.append({"video_id": vid, "group": g, "av": off_f1[AV][vid], "ac": off_f1[AC][vid],
                      "diff": off_f1[AV][vid] - off_f1[AC][vid],
                      "ceiling": 2 * tp / (k + len(gt)) if k + len(gt) else None,
                      "speech_share": sum(e - s for s, e in speech) / dur, "cuts_per_min": 60 * len(bv.shots) / dur,
                      "gt_per_min": 60 * len(gt) / dur, "gap_count_per_min": 60 * len(gaps) / dur,
                      "share_in_long_gaps": sum(e - s for s, e in gaps if e - s >= 10) / dur, "minutes": dur / 60,
                      "shared_frac": len(pair) / max(1, len(picks[AV]))})
    terciles = {}
    for key in ("speech_share", "cuts_per_min", "gt_per_min", "share_in_long_gaps"):
        order = sorted(clips, key=lambda c: (c[key], c["video_id"]))
        n = len(order)
        parts = [order[: n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
        terciles[key] = [{"range": [p[0][key], p[-1][key]], "av": mean(c["av"] for c in p), "ac": mean(c["ac"] for c in p),
                          "diff": clustered([(c["group"], c["diff"], 1) for c in p])} for p in parts]
    return {"n_clips": len(clips), "f1": {AV: mean(c["av"] for c in clips), AC: mean(c["ac"] for c in clips)},
            "ceiling_f1": mean(c["ceiling"] for c in clips), "tally": dict(tally),
            "hit_rates": {f"{n}|{k}": clustered(v) for (n, k), v in hits.items()},
            "unique_hit_rate_av_minus_ac": rate_diff(hits[AV, "unique"], hits[AC, "unique"]),
            "unique_by_source": {f"{n}|{s}": clustered(v) for (n, s), v in src_rows.items()},
            "unique_where": {f"{n}|{w}": c for (n, w), c in where.items()},
            "both_missed_cause": dict(cause), "oracle_missed_cause": dict(cause_o), "terciles": terciles,
            "clip_means": {k: mean(c[k] for c in clips) for k in ("speech_share", "cuts_per_min", "gt_per_min",
                           "share_in_long_gaps", "minutes", "shared_frac")}, "clips": clips}


def variants() -> dict[str, dict]:
    av = {"weights": dict(GF), "retime": DELAY}
    no_head = {"headroom_min_words": 0, "headroom_penalty": 0.0}
    no_vis = {"candidate_streams": ["nse", "sc"], "weights": {**GF, "vn": 0.0}}
    raw = {
        "A_cue": ("A_cue", av),
        "A_cue+headroom": ("A_cue", {**av, "headroom_min_words": 6, "headroom_penalty": 0.05}),
        "AV_v2": ("AV_v2", av),
        "AV_v2-vision": ("AV_v2", {**av, **no_vis}),
        "AV_v2-headroom": ("AV_v2", {**av, **no_head}),
        "AV_v2-vision-headroom": ("AV_v2", {**av, **no_vis, **no_head}),
    }
    return {n: {"name": n, "base": b, "options": copy.deepcopy(o)} for n, (b, o) in raw.items()}


def run_tune(args) -> dict:
    cfg = load_config(Path(args.config))
    if cfg["experiment"].get("allow_test") or cfg["dataset"]["split"] == "test":
        raise SystemExit("tune mode refuses test configs")
    f1, group = defaultdict(dict), {}
    for rec in load_records(cfg):
        ctx, _ = load_context(rec, cfg, need_visual=True)
        if not ctx.duration or ctx.ground_truth is None or ctx.audio_features is None or ctx.visual_features is None:
            continue
        k = k_for(rec, ctx.duration, cfg)
        group[rec.video_id] = rec.group or rec.video_id
        for n, spec in variants().items():
            s = run_selector(spec, ctx, k)
            f1[n][rec.video_id] = temporal_precision_recall_f1(s.times, ctx.ground_truth, TOL)["f1"]
        clear_context_cache()
    return {"n": len(group), "f1": {n: mean(v.values()) for n, v in f1.items()}, "group": group, "per_video": f1}


CONTRASTS = [("AV_v2", "A_cue"), ("AV_v2", "AV_v2-vision"), ("AV_v2", "AV_v2-headroom"),
             ("AV_v2-vision", "A_cue"), ("A_cue+headroom", "A_cue"), ("AV_v2-vision-headroom", "A_cue")]


def contrasts(res: dict) -> dict:
    out = {}
    for a, b in CONTRASTS:
        d = {v: res["per_video"][a][v] - res["per_video"][b][v] for v in res["group"]}
        out[f"{a} - {b}"] = {**clustered([(res["group"][v], x, 1) for v, x in d.items()]),
                             "p": wilcoxon_signed_rank(list(d.values()), [0.0] * len(d))["p_value"]}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["test", "tune"])
    p.add_argument("--config", required=True)
    p.add_argument("--exp", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    res = run_test(args) if args.mode == "test" else run_tune(args)
    if args.mode == "tune":
        res["contrasts"] = contrasts(res)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("clips", "per_video", "group")}))


if __name__ == "__main__":
    main()
