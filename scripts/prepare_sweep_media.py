"""Fetch and preprocess sweep clips (REFRAMED or MTG-AD) into one cache directory.

Membership comes from a sweep splits file (configs/reframed_sweep_splits.json,
configs/reframed_sweep_train_splits.json or configs/mtg_ad_sweep_splits.json) and
--subset dev|test. --shard i/n keeps every n-th video starting at i, so large sets run as
parallel jobs, each into its own cache directory.

A video is taken from --data-dir/videos if present, else copied from --source-dir. REFRAMED
clips missing from both are downloaded as scripts/prepare_reframed.py does; MTG-AD videos
are never downloaded from YouTube here (reported as missing). One bad video does not stop
the others; failures are listed in the report and the exit code is 1 if any failed.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.frozen_membership import frozen_video_ids  # noqa: E402
from src.utils.media import preprocess_video  # noqa: E402


def reframed_lookup(data_dir: Path, split: str):
    from src.datasets.reframed import download_metadata, download_video, load_split
    download_metadata(data_dir, files=(f"{split}.jsonl", "keys.zip"))
    clips = {c.video_id: c for c in load_split(data_dir, split)}
    return (lambda vid: f"{vid}.mp4",
            lambda vid: clips[vid].video_duration,
            lambda vid, out: download_video(clips[vid], out))


def mtg_lookup(data_dir: Path, split: str):
    from src.datasets.mtg_ad import download_annotations, load_split
    download_annotations(data_dir)
    videos = {v.video_id: v for v in load_split(data_dir, split)}

    def no_download(vid, out):
        raise FileNotFoundError(f"{vid}: not in the transfer copy; MTG-AD is not downloaded from YouTube here")
    return (lambda vid: videos[vid].video_filename, lambda vid: videos[vid].duration_seconds, no_download)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--subset", choices=("dev", "test", "long"), required=True,
                   help="long = a frozen Video-MME subset file (long or medium)")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--shard", default="0/1", help="i/n: keep videos i, i+n, i+2n, ...")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()

    config = json.loads(args.splits.read_text())
    ids = frozen_video_ids(config, args.subset)
    i, n = (int(x) for x in args.shard.split("/"))
    ids = ids[i::n]
    if config["dataset"] == "lmms-eval/Video-MME":
        def no_download(vid, out):
            raise FileNotFoundError(f"{vid}: download Video-MME with scripts/download_video_mme_subset.py first")
        filename, duration, download = (lambda vid: f"{vid}.mp4"), (lambda vid: None), no_download
    elif config["dataset"] == "google/mind-the-gap-inline-ad":
        split = config["dev"]["split"] if args.subset == "dev" else config["test"]["split"]
        filename, duration, download = mtg_lookup(args.data_dir, split)
    else:
        split = config["split"] if args.subset == "dev" else config["test"]["split"]
        filename, duration, download = reframed_lookup(args.data_dir, split)

    videos = args.data_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for k, vid in enumerate(ids, 1):
        t0 = time.time()
        row = {"video_id": vid}
        try:
            target = videos / filename(vid)
            source = args.source_dir / filename(vid) if args.source_dir else None
            if target.exists():
                row["source"] = "existing"
            elif source is not None and source.exists():
                shutil.copy2(source, target)
                row["source"] = "copied"
            else:
                download(vid, videos)
                row["source"] = "downloaded"
            manifest = preprocess_video(target, args.cache_dir / vid, fps=args.fps)
            info = manifest["media_info"]
            row.update(frames=len(manifest["frames"]), audio=bool(manifest["audio_path"]),
                       duration=info["duration"],
                       drift=None if duration(vid) is None else round(info["duration"] - duration(vid), 2))
        except Exception as exc:  # keep going; report every failure
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            failures.append(vid)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"[{k}/{len(ids)}] {vid} {row.get('source', '-')} "
              f"{'ERROR ' + row['error'] if 'error' in row else 'ok'} ({row['seconds']} s)", flush=True)
        args.report.write_text(json.dumps({"complete": False, "rows": rows}, indent=2) + "\n")

    args.report.write_text(json.dumps({"complete": not failures, "splits": str(args.splits), "subset": args.subset,
                                       "shard": args.shard, "failures": failures, "rows": rows}, indent=2) + "\n")
    print(f"done: {len(ids) - len(failures)}/{len(ids)} ok, failures {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
