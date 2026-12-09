#!/usr/bin/env python
"""Mirror a cue-bridge cache, repointing one recorded cue source at a readable copy.

For a user who can read a cache but not one file that its audio_cues.json records in
bridge_sources. Writes only under --output: every entry is a symlink to the original,
except audio_cues.json, whose single bridge_sources key is renamed. The recorded
sha256 is kept, and the copy must match it, so the freshness check still applies.

    python scripts/redirect_cue_source.py --bridge SRC --output DST --old PATH --new PATH
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

CUES = "audio_cues.json"


def redirect(bridge: Path, output: Path, old: str, new: Path) -> list[str]:
    digest = hashlib.sha256(new.read_bytes()).hexdigest()
    videos = sorted(d for d in bridge.iterdir() if d.is_dir())
    if not videos:
        raise ValueError(f"no video directories in {bridge}")
    if output.exists():
        raise ValueError(f"{output} already exists")
    records = {}
    for video in videos:  # validate everything before writing anything
        record = json.loads((video / CUES).read_text(encoding="utf-8"))
        sources = record.get("bridge_sources", {})
        if old not in sources:
            raise ValueError(f"{video.name}: {old} is not a recorded cue source")
        if sources[old] != digest:
            raise ValueError(f"{video.name}: {new} has sha256 {digest}, recorded {sources[old]}")
        record["bridge_sources"] = {(str(new) if k == old else k): v for k, v in sources.items()}
        records[video.name] = record
    for video in videos:
        target = output / video.name
        target.mkdir(parents=True)
        for entry in video.iterdir():
            if entry.name != CUES:
                (target / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        (target / CUES).write_text(json.dumps(records[video.name]), encoding="utf-8")
    return [v.name for v in videos]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--old", required=True, help="unreadable source path exactly as recorded")
    p.add_argument("--new", type=Path, required=True, help="readable copy of that file")
    args = p.parse_args(argv)
    done = redirect(args.bridge, args.output, args.old, args.new.resolve())
    print(f"mirrored {len(done)} videos into {args.output}; sha256 of {args.new} matched every record")
    return 0


if __name__ == "__main__":
    sys.exit(main())
