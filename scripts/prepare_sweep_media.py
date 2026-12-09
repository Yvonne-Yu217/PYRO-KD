"""Fetch and preprocess the sweep clips (tuning set and test-v2) into one cache.

Membership comes from configs/reframed_sweep_splits.json (see scripts/make_sweep_splits.py).
A video is taken from --source-dir/<id>.mp4 when present (e.g. the shared read-only
REFRAMED transfer), else from --data-dir/videos, else downloaded like
scripts/prepare_reframed.py does. One bad clip does not stop the others; failures are
listed in the report and the exit code is 1 if any clip failed.

    python scripts/prepare_sweep_media.py --data-dir $DATA --cache-dir $CACHE \
        --source-dir /scratch/yy5919/mtg-ad-transfer/Evaluation-datasets/reframed/videos \
        --report $REP/sweep-media.json
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.frozen_membership import frozen_video_ids  # noqa: E402
from src.datasets.reframed import download_metadata, download_video, load_split  # noqa: E402
from src.utils.media import preprocess_video  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--splits", type=Path, default=Path("configs/reframed_sweep_splits.json"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--subset", choices=("dev", "test", "both"), default="both")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()

    config = json.loads(args.splits.read_text())
    subsets = ("dev", "test") if args.subset == "both" else (args.subset,)
    wanted = [(s, vid) for s in subsets for vid in frozen_video_ids(config, s)]

    download_metadata(args.data_dir)
    clips = {c.video_id: c for split in ("validation", "test") for c in load_split(args.data_dir, split)}
    videos = args.data_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)

    rows, failures = [], []
    for i, (subset, vid) in enumerate(wanted, 1):
        t0 = time.time()
        row = {"subset": subset, "video_id": vid}
        try:
            target = videos / f"{vid}.mp4"
            if not target.exists() and args.source_dir and (args.source_dir / f"{vid}.mp4").exists():
                shutil.copy2(args.source_dir / f"{vid}.mp4", target)
                row["source"] = "copied"
            elif not target.exists():
                download_video(clips[vid], videos)
                row["source"] = "downloaded"
            else:
                row["source"] = "existing"
            manifest = preprocess_video(target, args.cache_dir / vid, fps=args.fps)
            info = manifest["media_info"]
            row.update(frames=len(manifest["frames"]), audio=bool(manifest["audio_path"]),
                       duration=info["duration"], drift=round(info["duration"] - clips[vid].video_duration, 2))
        except Exception as exc:  # keep going; report every failure
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            failures.append(vid)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"[{i}/{len(wanted)}] {subset} {vid} {row.get('source', '-')} "
              f"{'ERROR ' + row['error'] if 'error' in row else 'ok'} ({row['seconds']} s)", flush=True)
        args.report.write_text(json.dumps({"complete": False, "rows": rows}, indent=2) + "\n")

    args.report.write_text(json.dumps(
        {"complete": not failures, "splits": str(args.splits), "failures": failures, "rows": rows}, indent=2) + "\n")
    print(f"done: {len(wanted) - len(failures)}/{len(wanted)} ok, failures {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
