#!/usr/bin/env python
"""Dev-only check: does AV's tuned gap-fit weight (gf = 0) place moments where little can be said?

Selector-only; no MLLM and no GPU. Compares AV with gf off (the frozen weights) and on,
with every other weight unchanged, plus A_cue with its frozen weights as a reference.
Refuses to run unless dataset.split is "validation".

    python scripts/check_av_gap_fit.py --config configs/experiments/reframed_dev_nonzero_tuning.toml

Writes <experiment>/eval/av_gap_fit_check.json. The result is diagnostic: it changes no
frozen weight or result.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import temporal_precision_recall_f1  # noqa: E402
from src.experiments.config import ConfigError, get, load_config  # noqa: E402
from src.experiments.data import k_for, load_context, load_records  # noqa: E402
from src.experiments.io import experiment_dir, write_json  # noqa: E402
from src.generation.prompts import word_limit_for_gap  # noqa: E402
from src.selection.registry import resolve_spec, run_selector  # noqa: E402
from src.utils.audio_features import available_gap  # noqa: E402

# Frozen weights, as in configs/experiments/reframed_test_local.toml.
VARIANTS = {
    "AV_gf0.0": ("AV", {"gf": 0.0, "nse": 0.5, "sc": 1.0}),
    "AV_gf0.5": ("AV", {"gf": 0.5, "nse": 0.5, "sc": 1.0}),
    "A_cue": ("A_cue", {"gf": 0.5, "nse": 0.5, "sc": 0.5}),
}
TIGHT_WORDS = 6


def spec_for(label: str) -> dict:
    base, weights = VARIANTS[label]
    spec = resolve_spec(base)
    spec["options"].setdefault("weights", {}).update(weights)
    spec["name"] = label
    return spec


def source_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check(cfg: dict, records) -> dict:
    if get(cfg, "dataset.split") != "validation":
        raise ConfigError("this check runs on the validation split (dev) only")
    tol = float(get(cfg, "selection.tolerance_seconds", 2.0))
    rows = []
    for record in records:
        ctx, _ = load_context(record, cfg)
        if not ctx.duration or ctx.ground_truth is None or not ctx.audio_features:
            raise ConfigError(f"{record.video_id}: needs duration, ground truth and VAD features; {ctx.missing}")
        k = k_for(record, ctx.duration, cfg)
        speech = [tuple(s) for s in ctx.audio_features.get("speech", [])]
        for label in VARIANTS:
            sel = run_selector(spec_for(label), ctx, k)
            # "ok_degraded" means the audio cues were rejected or absent; the comparison is about them.
            if sel.status != "ok":
                raise ConfigError(f"{record.video_id}: {label} returned {sel.status}; {ctx.missing}")
            words = [word_limit_for_gap(available_gap(t, speech, ctx.duration)) for t in sel.times]
            rows.append({
                "video_id": record.video_id, "variant": label, "status": sel.status, "requested": k,
                "times": sel.times, "word_limits": words,
                "f1": temporal_precision_recall_f1(sel.times, ctx.ground_truth, tol)["f1"],
                "tight": sum(w < TIGHT_WORDS for w in words), "zero": sum(w == 0 for w in words),
            })
    if not rows:
        raise ConfigError("no dev videos to check")

    summary = {}
    for label in VARIANTS:
        mine = [r for r in rows if r["variant"] == label]
        words = [w for r in mine for w in r["word_limits"]]
        summary[label] = {
            "videos": len(mine),
            "statuses": sorted({r["status"] for r in mine}),
            "macro_f1": math.fsum(r["f1"] for r in mine) / len(mine),
            "requested": sum(r["requested"] for r in mine),
            "selected": len(words),
            "under_6_words": sum(r["tight"] for r in mine),
            "zero_words": sum(r["zero"] for r in mine),
            "mean_word_limit": math.fsum(words) / len(words) if words else None,
        }
    by = {(r["video_id"], r["variant"]): r for r in rows}
    videos = sorted({r["video_id"] for r in rows})
    paired = {}
    for metric in ("f1", "tight"):
        diffs = [by[v, "AV_gf0.5"][metric] - by[v, "AV_gf0.0"][metric] for v in videos]
        paired[metric] = {"higher": sum(d > 1e-12 for d in diffs), "same": sum(abs(d) <= 1e-12 for d in diffs),
                          "lower": sum(d < -1e-12 for d in diffs), "mean_difference": math.fsum(diffs) / len(diffs)}
    return {
        "scope": "dev only; diagnostic; selector-only", "source_sha": source_sha(), "tolerance_seconds": tol,
        "variants": {k: {"base": b, "weights": w} for k, (b, w) in VARIANTS.items()},
        "summary": summary, "paired_gf0.5_minus_gf0.0": paired, "per_video": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    result = check(cfg, load_records(cfg))
    path = write_json(experiment_dir(cfg, writes_outputs=False) / "eval" / "av_gap_fit_check.json", result)
    for label, s in result["summary"].items():
        print(f"{label}: videos={s['videos']} macroF1={s['macro_f1']:.4f} selected={s['selected']}/{s['requested']} "
              f"under6={s['under_6_words']} zero={s['zero_words']} statuses={s['statuses']}")
    print(f"gf0.5 - gf0.0: {result['paired_gf0.5_minus_gf0.0']}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
