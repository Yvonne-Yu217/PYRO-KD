"""Dialogue redundancy of generated AD (src/evaluation/soundtrack_redundancy.py).

    python scripts/evaluate_soundtrack_redundancy.py --cache-root $PYRO_CACHE \
        --generations run1.jsonl [run2.jsonl ...] --out redundancy.json

Reads each video's ASR from <cache-root>/<video_id>/audio_cues.json, scores the
final successful row of every moment id, and reports per run and per video.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.soundtrack_redundancy import dialogue_redundancy, summarize  # noqa: E402
from src.generation.outputs import final_rows, is_success, read_rows  # noqa: E402


def asr_segments(cache_root: Path, video_id: str, cache: dict) -> list[dict] | None:
    if video_id not in cache:
        path = cache_root / video_id / "audio_cues.json"
        try:
            asr = json.loads(path.read_text(encoding="utf-8")).get("asr") or {}
            cache[video_id] = list(asr.get("segments") or [])
        except (OSError, json.JSONDecodeError):
            cache[video_id] = None
    return cache[video_id]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--generations", nargs="+", required=True)
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cache_root, cache = Path(args.cache_root), {}
    report = {"window_seconds": args.window, "runs": {}}
    for path in args.generations:
        rows = [r for r in final_rows(read_rows(path)) if is_success(r)]
        per_video: dict[str, list] = {}
        missing = set()
        for row in rows:
            segs = asr_segments(cache_root, row["video_id"], cache)
            if segs is None:
                missing.add(row["video_id"])
                continue
            per_video.setdefault(row["video_id"], []).append(
                dialogue_redundancy(row["output"], segs, float(row["time"]), args.window))
        everything = [v for vals in per_video.values() for v in vals]
        report["runs"][Path(path).stem] = {
            "overall": summarize(everything),
            "video_means": {vid: summarize(vals)["mean"] for vid, vals in sorted(per_video.items())},
            "videos_without_asr": sorted(missing),
        }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["runs"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
