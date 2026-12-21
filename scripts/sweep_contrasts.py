"""Stage B0 of the AV timing x VLM sweep: predeclared selector-only contrasts on a test set.

Reads <experiment>/eval/selection_metrics.json (scripts/run_experiment.py --stage selector-only) and
reports, on the videos every core selector scored, macro F1 per pick set and the four contrasts
frozen at A6 (docs/results/av-timing-vlm/MATRIX.md):

    AV_v2_T11 - A_cue_T11   (main)
    A_cue_T11 - A_cue_T00
    AV_v2_T11 - AV_v2_T00
    AV_pf_T11 - A_cue_T11

Movie-clustered bootstrap CIs (REFRAMED clips grouped by movie; MTG-AD by video) and Wilcoxon
signed-rank p-values, Holm-adjusted across the four contrasts.

    python scripts/sweep_contrasts.py --metrics .../eval/selection_metrics.json --label rf-v2 --output-md out.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.significance import holm, wilcoxon_signed_rank  # noqa: E402

CONTRASTS = [("AV_v2_T11", "A_cue_T11"), ("A_cue_T11", "A_cue_T00"),
             ("AV_v2_T11", "AV_v2_T00"), ("AV_pf_T11", "A_cue_T11")]
ORDER = ["U", "A_cue_T00", "A_cue_T11", "AV_v2_T00", "AV_v2_T11", "AV_pf_T11", "O"]
def movies(root: Path | None) -> dict[str, str]:
    """REFRAMED video_id -> movie (imdb_id; test split decrypted). MTG-AD: none, so videos are their own groups."""
    if root is None:
        return {}
    from src.datasets.reframed import load_split
    return {c.video_id: c.movie_id for split in ("train", "validation", "test") for c in load_split(root, split)}


def fmt(p) -> str:
    return "n/a (no differing clips)" if p is None else f"{p:.3g}"


def mean(xs) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else float("nan")


def clustered_ci(diff: dict[str, float], group: dict[str, str], resamples: int, seed: int):
    by = defaultdict(list)
    for v, d in diff.items():
        by[group.get(v, v)].append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    stats = sorted(mean(d for g in (rng.choice(keys) for _ in keys) for d in by[g]) for _ in range(resamples))
    return stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1], len(keys)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--reframed-root", type=Path, help="REFRAMED dataset dir (*.jsonl) to group clips by movie")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-md", type=Path, required=True)
    p.add_argument("--output-json", type=Path)
    args = p.parse_args()

    data = json.loads(args.metrics.read_text())
    runs = data["runs"]
    f1 = {name: {v["video_id"]: v["f1"] for v in r["videos"]} for name, r in runs.items()}
    common = sorted(set(data["common_video_ids"]))
    group = movies(args.reframed_root)

    lines = [f"# Stage B0 selector-only: {args.label}", "",
             f"{len(common)} videos scored by every core selector (of {data['n_videos']}); "
             f"tolerance ±{data['tolerance_seconds']} s.", "",
             "| pick set | macro F1 (common videos) | scored | not run |", "|---|---|---|---|"]
    for name in [n for n in ORDER if n in f1] + [n for n in f1 if n not in ORDER]:
        lines.append(f"| {name} | {mean(f1[name][v] for v in common if v in f1[name]):.3f} | "
                     f"{len(f1[name])} | {runs[name]['not_run'] or ''} |")
    rows = []
    for a, b in CONTRASTS:
        if a not in f1 or b not in f1:
            continue
        diff = {v: f1[a][v] - f1[b][v] for v in common}
        lo, hi, n_groups = clustered_ci(diff, group, args.resamples, args.seed)
        w = wilcoxon_signed_rank([f1[a][v] for v in common], [f1[b][v] for v in common])
        rows.append({"contrast": f"{a} − {b}", "delta": mean(diff.values()), "ci95": [lo, hi],
                     "groups": n_groups, "p": w["p_value"], "wins": sum(d > 0 for d in diff.values()),
                     "losses": sum(d < 0 for d in diff.values())})
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    lines += ["", "| contrast | Δ F1 | 95% CI (clustered) | groups | wins/losses | Wilcoxon p | Holm p |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['contrast']} | {r['delta']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
                     f"{r['groups']} | {r['wins']}/{r['losses']} | {fmt(r['p'])} | {fmt(r['p_holm'])} |")
    args.output_md.write_text("\n".join(lines) + "\n")
    if args.output_json:
        args.output_json.write_text(json.dumps({"label": args.label, "common": common, "contrasts": rows}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
