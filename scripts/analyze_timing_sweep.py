"""Stage A analysis: choose each selector's timing on the tuning sets, with grouped cross-validation.

Inputs are scripts/sweep_timing.py outputs (one per tuning set). Clips are grouped by movie (REFRAMED,
from the sweep splits files) or by video (MTG-AD). For each selector family:

- CV estimate: 5 group folds; on each, pick the timing with the best mean F1 on the other folds
  (tie rule below) and score it on the held-out fold. Reported next to T00 on the same folds.
- Final choice: best mean F1 over all tuning clips, but any timing within --tie of the best
  loses to a simpler one (order: T00, snap grid, delay, fraction, visual, delay-visual).
- A_cue stays audio-only: its choice excludes the visual retimings (T31-T42); those are the
  AV_pf family at lambda 0.
- Movie-clustered bootstrap CI for (chosen - T00) on the tuning clips (descriptive; the test
  sets decide).

    python scripts/analyze_timing_sweep.py --sweep rf=timing-rf-val.json --sweep rf=timing-rf-train.json \
        --sweep mtg=timing-mtg.json --output-md stageA.md --output-json stageA.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

SPLITS = [Path("configs/reframed_sweep_splits.json"), Path("configs/reframed_sweep_train_splits.json")]
SIMPLICITY = ("T00", "T0", "T1", "T2", "T3", "T4")


def simplicity(timing: str) -> tuple[int, str]:
    for rank, prefix in enumerate(SIMPLICITY):
        if timing == prefix or (prefix != "T00" and timing.startswith(prefix) and timing != "T00"):
            return (rank, timing)
    return (len(SIMPLICITY), timing)


def movie_of() -> dict[str, str]:
    out = {}
    for path in SPLITS:
        if path.exists():
            for c in json.loads(path.read_text())["clips"]:
                out[c["video_id"]] = c["movie"]
    return out


def load(paths: list[str], merge_weights: bool = False) -> dict[str, dict[str, dict[str, float]]]:
    """family -> timing -> {video: f1}; several files (same dataset) are merged.

    merge_weights: an A3 grid family "AV_v2|vn1,mb0" joins family AV_v2 with choice key "T11|vn1,mb0",
    so CV chooses weights and timing together (preset weights keep the bare timing key)."""
    table: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        data = json.loads(Path(path).read_text())
        if not data.get("complete"):
            raise SystemExit(f"{path} is not complete")
        for name, res in data["results"].items():
            family, timing = name.split("@")
            if merge_weights and "|" in family:
                family, weights = family.split("|", 1)
                timing = f"{timing}|{weights}"
            for vid, row in res["per_video"].items():
                if "f1" in row:
                    table[family][timing][vid] = row["f1"]
    return table


def mean(xs) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else float("nan")


def choose(scores: dict[str, dict[str, float]], vids: list[str], tie: float) -> str:
    means = {t: mean(scores[t][v] for v in vids) for t in scores}
    best = max(means.values())
    eligible = [t for t, m in means.items() if m >= best - tie]
    return min(eligible, key=simplicity)


def folds(vids: list[str], group: dict[str, str], k: int, seed: int) -> list[list[str]]:
    groups = sorted({group[v] for v in vids})
    random.Random(seed).shuffle(groups)
    parts = [groups[i::k] for i in range(k)]
    return [[v for v in vids if group[v] in set(p)] for p in parts if p]


def clustered_ci(diff: dict[str, float], group: dict[str, str], resamples: int, seed: int) -> tuple[float, float, float]:
    by = defaultdict(list)
    for v, d in diff.items():
        by[group[v]].append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        draw = [rng.choice(keys) for _ in keys]
        vals = [d for g in draw for d in by[g]]
        stats.append(mean(vals))
    stats.sort()
    return mean(diff.values()), stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1]


VISUAL_TIMINGS = ("T3", "T4")  # retime to a visual moment: not allowed for the audio-only A_cue


def analyze(table, group, tie, k, seed, resamples):
    out = {}
    for family, scores in sorted(table.items()):
        if family == "A_cue":
            scores = {t: v for t, v in scores.items() if not t.startswith(VISUAL_TIMINGS)}
        vids = sorted(set.intersection(*(set(s) for s in scores.values())))
        cv_tuned, cv_t00, picks = [], [], []
        for fold in folds(vids, group, k, seed):
            train = [v for v in vids if v not in set(fold)]
            t = choose(scores, train, tie)
            picks.append(t)
            cv_tuned += [scores[t][v] for v in fold]
            cv_t00 += [scores["T00"][v] for v in fold]
        final = choose(scores, vids, tie)
        diff = {v: scores[final][v] - scores["T00"][v] for v in vids}
        d, lo, hi = clustered_ci(diff, group, resamples, seed)
        ranked = sorted(((mean(scores[t][v] for v in vids), t) for t in scores), reverse=True)
        out[family] = {
            "n_videos": len(vids), "n_groups": len({group[v] for v in vids}),
            "T00": mean(scores["T00"][v] for v in vids), "chosen": final,
            "chosen_f1": mean(scores[final][v] for v in vids),
            "chosen_minus_T00": d, "ci95": [lo, hi],
            "cv_tuned": mean(cv_tuned), "cv_T00": mean(cv_t00), "cv_fold_picks": picks,
            "top5": [(t, round(m, 4)) for m, t in ranked[:5]],
        }
    return out


def pooled_choice(tables: dict, tie: float) -> dict:
    """Per family: dataset-macro mean F1 per timing (timings present in every dataset), simplicity tie rule."""
    out = {}
    families = set.intersection(*(set(t) for t in tables.values()))
    for fam in sorted(families):
        if fam == "A_cue":
            keep = lambda t: not t.startswith(VISUAL_TIMINGS)  # noqa: E731
        else:
            keep = lambda t: True  # noqa: E731
        timings = set.intersection(*(set(t[fam]) for t in tables.values()))
        timings = {t for t in timings if keep(t)}
        per_ds = {ds: {t: mean(tab[fam][t].values()) for t in timings} for ds, tab in tables.items()}
        macro = {t: mean(per_ds[ds][t] for ds in tables) for t in timings}
        best = max(macro.values())
        chosen = min((t for t, m in macro.items() if m >= best - tie), key=simplicity)
        out[fam] = {"T00": macro["T00"], "chosen": chosen, "chosen_f1": macro[chosen],
                    "delta_by_dataset": {ds: per_ds[ds][chosen] - per_ds[ds]["T00"] for ds in tables},
                    "top3": [(t, round(m, 4)) for m, t in sorted(((m, t) for t, m in macro.items()), reverse=True)[:3]]}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sweep", action="append", required=True, help="dataset=path; repeat to merge files")
    p.add_argument("--tie", type=float, default=0.005)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--merge-weights", action="store_true", help="A3 grid: choose weights and timing jointly")
    p.add_argument("--output-md", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    by_dataset = defaultdict(list)
    for item in args.sweep:
        ds, path = item.split("=", 1)
        by_dataset[ds].append(path)
    movies = movie_of()
    report, lines = {}, ["# Stage A: timing choice on the tuning sets", "",
                         f"Tie rule {args.tie}; {args.folds} group folds; movie-clustered bootstrap "
                         f"{args.resamples} resamples (descriptive). Tuning data only.", ""]
    for ds, paths in sorted(by_dataset.items()):
        table = load(paths, args.merge_weights)
        vids = {v for fam in table.values() for t in fam.values() for v in t}
        group = {v: movies.get(v, v) for v in vids} if ds.startswith("rf") else {v: v for v in vids}
        res = analyze(table, group, args.tie, args.folds, args.seed, args.resamples)
        report[ds] = res
        lines += [f"## {ds} ({', '.join(paths)})", "",
                  "| selector | clips | groups | T00 | chosen | chosen F1 | Δ vs T00 [95% CI] | CV tuned | CV T00 | fold picks |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for fam, r in res.items():
            lines.append(f"| {fam} | {r['n_videos']} | {r['n_groups']} | {r['T00']:.3f} | {r['chosen']} | "
                         f"{r['chosen_f1']:.3f} | {r['chosen_minus_T00']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
                         f"{r['cv_tuned']:.3f} | {r['cv_T00']:.3f} | {' '.join(r['cv_fold_picks'])} |")
        lines.append("")
    if len(by_dataset) > 1:
        pooled = pooled_choice({ds: load(paths, args.merge_weights) for ds, paths in by_dataset.items()}, args.tie)
        report["_pooled"] = pooled
        names = sorted(by_dataset)
        lines += ["## Pooled across datasets (each dataset's mean F1 weighted equally)", "",
                  "| selector | T00 | chosen | chosen F1 | " + " | ".join(f"Δ {d}" for d in names) + " | top 3 |",
                  "|---|---|---|---|" + "---|" * len(names) + "---|"]
        for fam, r in pooled.items():
            lines.append(f"| {fam} | {r['T00']:.3f} | {r['chosen']} | {r['chosen_f1']:.3f} | "
                         + " | ".join(f"{r['delta_by_dataset'][d]:+.3f}" for d in names)
                         + " | " + ", ".join(f"{t} {m:.3f}" for t, m in r["top3"]) + " |")
        lines.append("")
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    args.output_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
