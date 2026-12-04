"""Predeclared soundtrack-residual contrasts on per-clip selector-only F1 (plan section 5-6).

    python scripts/analyze_sr_contrasts.py --metrics <experiment>/eval/selection_metrics.json \
        --out <experiment>/eval/sr_contrasts.json

For each contrast (a - b) on the clips both runs scored: mean difference, a movie-clustered paired
bootstrap 95% CI (resample movies with replacement, keep each movie's clips together; 10,000 resamples,
seed 0), an exact or normal-approximation Wilcoxon signed-rank test on clip differences, and Holm
adjustment across the contrasts. The movie of a clip is its `group` field in selection_metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from scipy.stats import wilcoxon

CONTRASTS = (("AV_sr_flat", "V_sr_flat"), ("AV_sr_hier", "AV_sr_flat"), ("AV_sr_flat", "AV_v2"))


def clustered_bootstrap(diffs_by_movie: dict[str, list[float]], resamples: int = 10000, seed: int = 0):
    movies = sorted(diffs_by_movie)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        values = [d for m in rng.choices(movies, k=len(movies)) for d in diffs_by_movie[m]]
        means.append(sum(values) / len(values))
    means.sort()
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def holm(pvalues: list[float | None]) -> list[float | None]:
    present = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    m, adjusted, running = len(present), [None] * len(pvalues), 0.0
    for rank, (p, i) in enumerate(present):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def contrast(runs: dict, a: str, b: str, metric: str, resamples: int, seed: int) -> dict:
    va = {v["video_id"]: v for v in runs[a]["videos"] if v.get(metric) is not None}
    vb = {v["video_id"]: v for v in runs[b]["videos"] if v.get(metric) is not None}
    shared = sorted(set(va) & set(vb))
    by_movie: dict[str, list[float]] = {}
    diffs = []
    for vid in shared:
        d = float(va[vid][metric]) - float(vb[vid][metric])
        diffs.append(d)
        by_movie.setdefault(str(va[vid].get("group") or vid), []).append(d)
    out = {"contrast": f"{a} - {b}", "metric": metric, "n_clips": len(shared), "n_movies": len(by_movie)}
    if not diffs:
        return {**out, "mean_diff": None, "ci95": None, "wilcoxon_p": None}
    lo, hi = clustered_bootstrap(by_movie, resamples, seed)
    nonzero = [d for d in diffs if d != 0]
    p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 1 and any(nonzero) else None
    return {**out, "mean_diff": sum(diffs) / len(diffs), "ci95": [lo, hi], "wilcoxon_p": p,
            "n_nonzero": len(nonzero)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    runs = json.loads(args.metrics.read_text(encoding="utf-8"))["runs"]
    rows = [contrast(runs, a, b, args.metric, args.resamples, args.seed) for a, b in CONTRASTS]
    for row, p in zip(rows, holm([r["wilcoxon_p"] for r in rows])):
        row["p_holm"] = p
    report = {"source": str(args.metrics), "metric": args.metric, "resamples": args.resamples,
              "seed": args.seed, "bootstrap": "movie-clustered paired", "contrasts": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        ci = "n/a" if r["ci95"] is None else f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        mean = "n/a" if r["mean_diff"] is None else f"{r['mean_diff']:+.3f}"
        print(f"{r['contrast']}: clips {r['n_clips']}, movies {r['n_movies']}, mean {mean} {ci}, "
              f"wilcoxon p {r['wilcoxon_p']}, holm {r['p_holm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
