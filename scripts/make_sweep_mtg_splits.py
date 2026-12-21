"""MTG-AD memberships for the AV timing x VLM sweep, fixed before any sweep result.

Writes configs/mtg_ad_sweep_splits.json in the configs/mtg_ad_splits.json schema (never
touched), so src/experiments/data.py resolves it unchanged:
  dev.videos     -> tuning set: a category-stratified seeded sample of validation videos,
                    excluding the frozen 10 dev videos (dataset.subset = "dev")
  test.video_ids -> all 101 official test videos (dataset.subset = "test_sample")
Unavailable videos stay listed and are reported as missing, never replaced.

    python scripts/make_sweep_mtg_splits.py --data-dir data/mtg-ad
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.mtg_ad import download_annotations, load_split, select_stratified  # noqa: E402

FROZEN = Path("configs/mtg_ad_splits.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data/mtg-ad"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-tune", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("configs/mtg_ad_sweep_splits.json"))
    args = p.parse_args()
    if args.out.resolve() == FROZEN.resolve():
        raise SystemExit("refusing to overwrite the frozen splits")

    download_annotations(args.data_dir)
    frozen = json.loads(FROZEN.read_text())
    dev_ids = {v["video_id"] for v in frozen["dev"]["videos"]}
    validation = load_split(args.data_dir, "validation")
    test = load_split(args.data_dir, "test")
    pool = [v for v in validation if v.video_id not in dev_ids]
    tune = select_stratified(pool, args.num_tune, seed=args.seed)
    test_all = sorted(test, key=lambda v: v.video_id)

    def summary(videos):
        return {"num_videos": len(videos), "total_minutes": round(sum(v.duration_seconds for v in videos) / 60, 1),
                "categories": dict(sorted(Counter(v.category for v in videos).items()))}

    record = {
        "dataset": "google/mind-the-gap-inline-ad",
        "seed": args.seed,
        "use": "AV timing x VLM sweep. dev = tuning set; test = all official test videos, run once after the sweep freeze.",
        "k_rule": frozen["k_rule"],
        "frozen_splits_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        "script": "scripts/make_sweep_mtg_splits.py",
        "dev": {
            "split": "validation",
            "selection": f"category-stratified seeded sample (select_stratified) of validation minus the frozen 10 dev videos; {args.num_tune} videos",
            "excluded_dev_ids": sorted(dev_ids),
            **summary(tune),
            "videos": [{"video_id": v.video_id, "category": v.category, "duration_seconds": v.duration_seconds,
                        "has_speech": bool(v.transcript)} for v in tune],
        },
        "test": {
            "split": "test",
            "selection": "all official test videos",
            **summary(test_all),
            "video_ids": [v.video_id for v in test_all],
        },
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"validation {len(validation)} (pool {len(pool)}) -> tune {len(tune)} ({record['dev']['total_minutes']} min); "
          f"test {len(test_all)} ({record['test']['total_minutes']} min)")


if __name__ == "__main__":
    main()
