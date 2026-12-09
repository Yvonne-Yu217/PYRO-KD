"""Split REFRAMED train movies into a sweep tuning half and a held-out test half (Test B).

Written before any sweep tuning result exists; see docs/results/av-timing-vlm/MATRIX.md.
Output configs/reframed_sweep_train_splits.json uses the frozen-splits schema, so the
existing tools work with dataset.split = "train":
  clips          -> tuning half  (dataset.subset = "dev")
  test.video_ids -> Test B       (dataset.subset = "test_sample")

Rules (no labels, cue counts or text are used beyond binary availability):
- Eligible clip: nonempty US or UK AD and nonempty subtitles (the select_test rule).
- Movies with an eligible clip are sorted, shuffled with the seed and cut in half;
  the movies that supplied the P1 prompt examples are forced into the tuning half.
- Per movie, eligible clips are sorted by video_id, shuffled with the seed, and the
  first --per-movie are taken.

    python scripts/make_sweep_train_splits.py --data-dir data/reframed
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.reframed import download_metadata, load_split, merge_cues  # noqa: E402

FROZEN = Path("configs/reframed_splits.json")


def p1_movies(root: Path) -> list[str]:
    """The three movies scripts/prepare_prompt_exemplars.py picks (same deterministic rule)."""
    excluded = {c.movie_id for split in ("validation", "test") for c in load_split(root, split)}
    used: list[str] = []
    for clip in sorted(load_split(root, "train"), key=lambda c: c.video_id):
        if clip.movie_id in excluded or clip.movie_id in used:
            continue
        for cue in merge_cues(clip.ad_us):
            text = " ".join(cue.text.split())
            if 6 <= len(text.split()) <= 25 and text.endswith((".", "!", "?")) and 0 <= cue.start < cue.end:
                used.append(clip.movie_id)
                break
        if len(used) == 3:
            break
    return used


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data/reframed"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-movie", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("configs/reframed_sweep_train_splits.json"))
    args = p.parse_args()
    if args.out.resolve() == FROZEN.resolve():
        raise SystemExit("refusing to overwrite the frozen splits")

    download_metadata(args.data_dir, files=("train.jsonl", "validation.jsonl", "test.jsonl", "keys.zip"))
    train = load_split(args.data_dir, "train")
    by_movie: dict[str, list] = {}
    for c in train:
        if (c.ad_us or c.ad_uk) and c.subtitles:
            by_movie.setdefault(c.movie_id, []).append(c)

    rng = random.Random(args.seed)
    movies = sorted(by_movie)
    rng.shuffle(movies)
    forced = [m for m in p1_movies(args.data_dir) if m in by_movie]
    rest = [m for m in movies if m not in forced]
    n_tune = len(movies) // 2
    tune_movies = forced + rest[: n_tune - len(forced)]
    test_movies = rest[n_tune - len(forced):]
    assert not set(tune_movies) & set(test_movies) and len(tune_movies) + len(test_movies) == len(movies)

    def take(movie_ids):
        out = []
        for m in movie_ids:
            clips = sorted(by_movie[m], key=lambda c: c.video_id)
            random.Random(f"{args.seed}:{m}").shuffle(clips)
            out.extend(clips[: args.per_movie])
        return out

    tune, test = take(tune_movies), take(test_movies)

    def summary(clips):
        return {"num_clips": len(clips), "num_movies": len({c.movie_id for c in clips}),
                "total_minutes": round(sum(c.video_duration for c in clips) / 60, 1),
                "per_movie_counts": dict(sorted(Counter(c.movie_id for c in clips).items()))}

    frozen = json.loads(FROZEN.read_text())
    record = {
        "dataset": "igorsterner/reframed",
        "split": "train",
        "seed": args.seed,
        "use": "AV timing x VLM sweep. clips = train tuning half (subset dev); test = Test B, held-out train movies (subset test_sample), run once after the sweep freeze. Not the official REFRAMED test.",
        "selection": f"eligible = US-or-UK AD and subtitles available; movies seeded-shuffled and halved, P1 example movies forced to tuning; {args.per_movie} seeded clips per movie",
        "k_rule": frozen["k_rule"],
        "p1_movies_in_tuning": forced,
        "eligible_clips": sum(len(v) for v in by_movie.values()),
        "eligible_movies": len(movies),
        "metadata_sha256": {s: sha256(args.data_dir / f"{s}.jsonl") for s in ("train", "validation", "test")},
        "script": "scripts/make_sweep_train_splits.py",
        "tune": summary(tune),
        "test": {"split": "train", "video_ids": [c.video_id for c in test], **summary(test)},
        "clips": [{"video_id": c.video_id, "movie": c.rottentomatoes_id, "imdb_id": c.imdb_id,
                   "video_duration": c.video_duration} for c in tune],
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"train eligible {record['eligible_clips']} clips / {len(movies)} movies -> "
          f"tune {len(tune)} clips / {len(tune_movies)} movies ({record['tune']['total_minutes']} min), "
          f"Test B {len(test)} clips / {len(test_movies)} movies ({record['test']['total_minutes']} min); P1 movies {forced}")


if __name__ == "__main__":
    main()
