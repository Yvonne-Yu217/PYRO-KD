"""Write the tuning and test-v2 memberships for the AV timing x VLM sweep.

Writes configs/reframed_sweep_splits.json in the same schema as the frozen
configs/reframed_splits.json (never touched), so every existing tool works:
`clips` holds the tuning set (dataset.subset = "dev") and `test.video_ids` holds
test-v2 (dataset.subset = "test_sample"); the K rule is copied from the frozen file.
Both new sets reuse the frozen test's
selection rule (`select_test`: movie-balanced round-robin, seeded, binary US-or-UK
AD + subtitle availability only), run over the whole split:

- tune:    REFRAMED validation minus the 10 dev (pilot) clips.
- test-v2: REFRAMED test minus the frozen 30. Because the rule is a seeded
           round-robin, its first 30 picks over the full split are exactly the
           frozen 30 (checked here); test-v2 is the remainder, in pick order.

Example (metadata only, no video traffic):
    python scripts/make_sweep_splits.py --data-dir data/reframed
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.reframed import TEST_SELECTION_VERSION, download_metadata, load_split, select_test  # noqa: E402

FROZEN = Path("configs/reframed_splits.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(clips) -> dict:
    return {
        "video_ids": [c.video_id for c in clips],
        "num_clips": len(clips),
        "num_movies": len({c.movie_id for c in clips}),
        "per_movie_counts": dict(sorted(Counter(c.movie_id for c in clips).items())),
        "total_minutes": round(sum(c.video_duration for c in clips) / 60, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/reframed"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("configs/reframed_sweep_splits.json"))
    args = parser.parse_args()
    if args.out.resolve() == FROZEN.resolve():
        raise SystemExit(f"refusing to overwrite the frozen {FROZEN}")

    download_metadata(args.data_dir)
    frozen = json.loads(FROZEN.read_text())
    dev_ids = {c["video_id"] for c in frozen["clips"]}
    frozen_test = list(frozen["test"]["video_ids"])

    validation = load_split(args.data_dir, "validation")
    test = load_split(args.data_dir, "test")

    test_order = select_test(test, len(test), seed=args.seed)
    if [c.video_id for c in test_order[: len(frozen_test)]] != frozen_test:
        raise SystemExit("select_test over the full test split does not start with the frozen 30; stop")
    test_v2 = test_order[len(frozen_test):]

    val_order = select_test(validation, len(validation), seed=args.seed)
    tune = [c for c in val_order if c.video_id not in dev_ids]
    missing_dev = dev_ids - {c.video_id for c in validation}
    if missing_dev:
        raise SystemExit(f"dev clips not in validation metadata: {sorted(missing_dev)}")

    frozen_movies = {c.movie_id for c in test if c.video_id in set(frozen_test)}
    dev_movies = {c.movie_id for c in validation if c.video_id in dev_ids}
    provenance = {
        "dataset": "igorsterner/reframed",
        "seed": args.seed,
        "selection": "select_test rule (" + TEST_SELECTION_VERSION + ") over the whole split",
        "frozen_splits_sha256": sha256(FROZEN),
        "metadata_sha256": {
            name: sha256(args.data_dir / name) for name in ("validation.jsonl", "test.jsonl")
        },
        "script": "scripts/make_sweep_splits.py",
    }

    tune_summary, test_summary = summary(tune), summary(test_v2)
    record = {
        **provenance,
        "split": "validation",
        "use": "AV timing x VLM sweep. clips = tuning set (subset dev); test = test-v2 (subset test_sample), run once after the sweep freeze",
        "k_rule": frozen["k_rule"],
        "tune": {
            "eligible_in_split": len(val_order),
            "excluded_dev_ids": sorted(dev_ids),
            "movies_shared_with_dev": len({c.movie_id for c in tune} & dev_movies),
            **{k: v for k, v in tune_summary.items() if k != "video_ids"},
        },
        "test": {
            "split": "test",
            "selection": provenance["selection"] + "; frozen 30 removed",
            "selection_version": TEST_SELECTION_VERSION,
            "eligible_in_split": len(test_order),
            "excluded_frozen_test_ids": frozen_test,
            "movies_shared_with_frozen_test": len({c.movie_id for c in test_v2} & frozen_movies),
            **test_summary,
        },
        "clips": [
            {"video_id": c.video_id, "movie": c.rottentomatoes_id, "imdb_id": c.imdb_id,
             "video_duration": c.video_duration}
            for c in tune
        ],
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    tune_record, test_record = {"tune": tune_summary, **record["tune"]}, {"test": test_summary, **record["test"]}
    print(f"validation {len(validation)} clips, eligible {len(val_order)} -> tune {len(tune)} "
          f"({tune_summary['num_movies']} movies, {tune_summary['total_minutes']} min, "
          f"{tune_record['movies_shared_with_dev']} movies shared with dev)")
    print(f"test {len(test)} clips, eligible {len(test_order)} -> test-v2 {len(test_v2)} "
          f"({test_summary['num_movies']} movies, {test_summary['total_minutes']} min, "
          f"{test_record['movies_shared_with_frozen_test']} movies shared with the frozen 30)")


if __name__ == "__main__":
    main()
