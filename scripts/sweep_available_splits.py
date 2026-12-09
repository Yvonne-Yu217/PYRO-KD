"""Restrict one subset of a sweep splits file to clips whose feature caches are complete.

Used only to drive speech cues and the bridge; the committed membership is unchanged and
the missing clips are listed in the output under "missing".
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.frozen_membership import frozen_video_ids  # noqa: E402

REQUIRED = ("manifest.json", "audio_features.json", "speech_features.json", "event_features.json",
            "onset_features.json", "visual_features.json")


def restrict(config: dict, subset: str, keep: set[str]) -> dict:
    out = json.loads(json.dumps(config))
    if config["dataset"] == "lmms-eval/Video-MME":
        out["videos"] = [v for v in config["videos"] if v["video_id"] in keep]
    elif config["dataset"] == "google/mind-the-gap-inline-ad":
        if subset == "dev":
            out["dev"]["videos"] = [v for v in config["dev"]["videos"] if v["video_id"] in keep]
        else:
            out["test"]["video_ids"] = [v for v in config["test"]["video_ids"] if v in keep]
    elif subset == "dev":
        out["clips"] = [c for c in config["clips"] if c["video_id"] in keep]
    else:
        out["test"]["video_ids"] = [v for v in config["test"]["video_ids"] if v in keep]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--subset", choices=("dev", "test", "long"), required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.splits.read_text())
    ids = frozen_video_ids(config, args.subset)
    keep = {i for i in ids if all((args.cache_dir / i / f).exists() for f in REQUIRED)}
    out = restrict(config, args.subset, keep)
    out["derived_from"] = str(args.splits)
    out["missing"] = {args.subset: [i for i in ids if i not in keep]}
    frozen_video_ids(out, args.subset)  # still valid
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{args.subset}: {len(keep)}/{len(ids)} complete; missing {out['missing'][args.subset]}")


if __name__ == "__main__":
    main()
