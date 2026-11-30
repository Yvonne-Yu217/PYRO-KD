"""Dev-only weight tuning for the two-stage selector (proposal §5.1, Risk 6).

Grid search over a few weights, scored by macro F1 at the primary tolerance,
with k-fold cross-validation over videos: for each fold the best grid point on
the training videos is scored on the held-out videos, which estimates how much
the tuned weights overfit. The final weights are the best on all dev videos.
Never runs on test (refuses unless dataset.split is "validation").
"""

from __future__ import annotations

import copy
import itertools
import math
import random
from typing import Any

from src.evaluation.metrics import temporal_precision_recall_f1
from src.experiments.config import ConfigError, get
from src.experiments.data import k_for, load_context
from src.generation.prompts import word_limit_for_gap
from src.selection.registry import resolve_spec, run_selector
from src.utils.audio_features import available_gap


def _set(options: dict, dotted: str, value: Any) -> None:
    node = options
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def grid_points(grid: dict[str, list]) -> list[dict[str, Any]]:
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def tune(cfg: dict, records, base: str = "AV", grid: dict[str, list] | None = None, folds: int = 5) -> dict:
    if get(cfg, "dataset.split") != "validation":
        raise ConfigError("tuning runs on the validation split (dev) only")
    grid = grid or get(cfg, "tuning.grid") or {"weights.nse": [-0.5, 0.0, 0.5], "weights.sc": [0.0, 0.5], "weights.gf": [0.0, 0.5]}
    tol = float(get(cfg, "selection.tolerance_seconds", 2.0))
    headroom_min_words = int(get(cfg, "tuning.headroom_min_words", 0) or 0)
    headroom_penalty = float(get(cfg, "tuning.headroom_penalty", 0.0) or 0.0)
    points = grid_points(grid)
    contexts = []
    for r in records:
        ctx, _ = load_context(r, cfg)
        if ctx.duration and ctx.ground_truth is not None:
            contexts.append((r.video_id, ctx, k_for(r, ctx.duration, cfg)))
    f1_scores: dict[int, dict[str, float | None]] = {}
    obj_scores: dict[int, dict[str, float | None]] = {}
    for i, point in enumerate(points):
        spec = resolve_spec(base)
        options = copy.deepcopy(spec.get("options", {}))
        for key, value in point.items():
            _set(options, key, value)
        spec = {**spec, "name": f"{base}-grid{i}", "options": options}
        per_video_f1 = {}
        per_video_obj = {}
        for vid, ctx, k in contexts:
            sel = run_selector(spec, ctx, k)
            if sel.status in ("ok", "ok_degraded"):
                f1 = temporal_precision_recall_f1(sel.times, ctx.ground_truth, tol)["f1"]
                obj = f1
                if headroom_min_words > 0 and headroom_penalty > 0 and sel.times and ctx.audio_features:
                    speech = [tuple(s) for s in ctx.audio_features.get("speech", [])]
                    low = sum(
                        word_limit_for_gap(available_gap(t, speech, ctx.duration)) < headroom_min_words
                        for t in sel.times
                    )
                    obj = f1 - headroom_penalty * (low / len(sel.times))
                per_video_f1[vid] = f1
                per_video_obj[vid] = obj
            else:
                per_video_f1[vid] = None
                per_video_obj[vid] = None
        f1_scores[i] = per_video_f1
        obj_scores[i] = per_video_obj

    def mean_score(table: dict[int, dict[str, float | None]], i: int, ids) -> float | None:
        vals = [table[i][v] for v in ids if table[i].get(v) is not None]
        return math.fsum(vals) / len(vals) if vals else None

    def rank(i: int, ids):
        value = mean_score(obj_scores, i, ids)
        return (-math.inf if value is None else value, -i)

    ids = sorted(v for v, _, _ in contexts)
    # Fix the eligible cohort across all grid points so mixed-modality grids or
    # partial caches never compare means over different video subsets.
    cohort = [v for v in ids if all(f1_scores[i].get(v) is not None for i in range(len(points)))]
    if not cohort:
        raise ConfigError(
            f"no dev videos have valid scores across all {len(points)} tuning grid points (common cohort is empty)"
        )
    ids = cohort
    rng = random.Random(int(get(cfg, "experiment.seed", 0)))
    shuffled = ids[:]
    rng.shuffle(shuffled)
    folds = max(2, min(folds, len(ids))) if len(ids) >= 2 else 1
    cv = []
    for f in range(folds if len(ids) >= 2 else 0):
        held = set(shuffled[f::folds])
        train = [v for v in ids if v not in held]
        best = max(range(len(points)), key=lambda i: rank(i, train))
        cv.append({"fold": f, "held_out": sorted(held), "best_point": points[best],
                   "train_f1": mean_score(f1_scores, best, train),
                   "held_out_f1": mean_score(f1_scores, best, held),
                   "train_objective": mean_score(obj_scores, best, train),
                   "held_out_objective": mean_score(obj_scores, best, held)})
    best_all = max(range(len(points)), key=lambda i: rank(i, ids))
    held_scores = [c["held_out_f1"] for c in cv if c["held_out_f1"] is not None]
    objective_desc = f"macro F1 at +/-{tol} s"
    if headroom_min_words > 0 and headroom_penalty > 0:
        objective_desc += f" - {headroom_penalty} * frac(words < {headroom_min_words})"
    return {
        "base": base, "grid": grid, "n_videos": len(contexts),
        "n_videos_scored": len(cohort),
        "objective": objective_desc,
        "headroom_min_words": headroom_min_words,
        "headroom_penalty": headroom_penalty,
        "best": points[best_all],
        "best_f1": mean_score(f1_scores, best_all, ids),
        "best_objective": mean_score(obj_scores, best_all, ids),
        "cv": cv, "cv_held_out_mean_f1": (math.fsum(held_scores) / len(held_scores)) if held_scores else None,
        "all_points": [
            {"point": p, "f1": mean_score(f1_scores, i, ids), "objective": mean_score(obj_scores, i, ids)}
            for i, p in enumerate(points)
        ],
        "note": "dev only; apply the result through [selectors.AV] in the config, then evaluate test once",
    }
