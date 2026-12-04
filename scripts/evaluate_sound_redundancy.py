"""Sound redundancy of generated AD (src/evaluation/sound_redundancy.py). Exploratory.

    python scripts/evaluate_sound_redundancy.py --cache-root $PYRO_CACHE \
        --generations run1.jsonl [run2.jsonl ...] --out sound_redundancy.json

Reads tagger posteriors from <cache-root>/<video_id>/audio_cues.json, the concept-sound pairs and
thresholds from configs/soundtrack_residual.json, and scores the final successful row of every moment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.sound_redundancy import sound_redundancy, summarize  # noqa: E402
from src.generation.outputs import final_rows, is_success, read_rows  # noqa: E402
from src.selection.soundtrack_residual import audio_tracks, load_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--generations", nargs="+", required=True)
    ap.add_argument("--config", default="configs/soundtrack_residual.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    pairs = {c["id"]: list(c["sounds"]) for c in cfg["concepts"] if c["sounds"]}
    labels = {s for sounds in pairs.values() for s in sounds}
    window = float(cfg["audio"]["window_seconds"])
    threshold = float(cfg["audio"]["posterior_saturation"])
    cache_root, tracks_by_video = Path(args.cache_root), {}

    def tracks_for(video_id):
        if video_id not in tracks_by_video:
            try:
                cues = json.loads((cache_root / video_id / "audio_cues.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cues = None
            tracks_by_video[video_id] = audio_tracks(cues, labels)
        return tracks_by_video[video_id]

    report = {"window_seconds": window, "threshold": threshold, "config": args.config, "runs": {}}
    for path in args.generations:
        per_video: dict[str, list] = {}
        missing = set()
        for row in (r for r in final_rows(read_rows(path)) if is_success(r)):
            tracks = tracks_for(row["video_id"])
            if tracks is None:
                missing.add(row["video_id"])
                continue
            per_video.setdefault(row["video_id"], []).append(
                sound_redundancy(row["output"], float(row["time"]), tracks, pairs, window, threshold))
        report["runs"][Path(path).stem] = {
            "overall": summarize([i for items in per_video.values() for i in items]),
            "videos": {vid: summarize(items) for vid, items in sorted(per_video.items())},
            "videos_without_tagger": sorted(missing),
        }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v["overall"] for k, v in report["runs"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
