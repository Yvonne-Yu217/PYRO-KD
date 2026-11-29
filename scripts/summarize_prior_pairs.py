#!/usr/bin/env python
"""Aggregate P0-versus-variant length findings over every selector's paired generations.

    python scripts/summarize_prior_pairs.py --generations <dir> [--variant P1]

Expects pipeline file names ad-<selector>-<prior>-<model>-tl<0|1>-<hash>.jsonl. Moments are
paired by id within a selector, exactly as in compare_prior_outputs.py (final rows only;
cut-off and failed generations are counted but not paired; over-budget decodes are kept).
Selectors share videos and some moments, so pairs are not independent; "unique_moments"
repeats the headline numbers on one pair per (video, time). No significance test is run and
no caption quality is measured.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_prior_outputs import complete_text, measure  # noqa: E402
from src.generation.outputs import final_rows, read_rows  # noqa: E402

NAME = re.compile(r"^ad-(?P<selector>.+)-(?P<prior>P[0-9][A-Z]?)-[^-]+-tl[01]-[0-9a-f]+\.jsonl$")
BANDS = ((1, 8), (9, 15), (16, 30), (31, 60), (61, None))
WORDS_TRACKED = ("appears", "background", "foreground", "visible", "scene")


def outcome(row: dict) -> str:
    if row.get("hit_token_limit"):
        return "token_limit"
    if not row.get("error"):
        return "valid"
    return "over_budget" if "word" in str(row["error"]) else "other_error"


def stats(pairs: list[dict]) -> dict:
    if not pairs:
        return {"n": 0}
    out = {"n": len(pairs)}
    for side in ("baseline", "variant"):
        words = sum(p[side]["words"] for p in pairs)
        sentences = sum(p[side]["sentences"] for p in pairs)
        out[side] = {
            "mean_words": words / len(pairs), "mean_sentences": sentences / len(pairs),
            "words_per_sentence": words / sentences if sentences else None,
            "over_budget": sum(bool(p[side]["over_budget"]) for p in pairs),
        }
    differences = [p["variant"]["words"] - p["baseline"]["words"] for p in pairs]
    out.update(variant_longer=sum(d > 0 for d in differences), same_length=sum(d == 0 for d in differences),
               variant_shorter=sum(d < 0 for d in differences), total_word_increase=sum(differences))
    return out


def summarize(directory: Path, variant: str = "P1", baseline: str = "P0") -> dict:
    files = {}
    for path in sorted(directory.glob("ad-*.jsonl")):
        match = NAME.match(path.name)
        if match and match["prior"] in (baseline, variant):
            key = (match["selector"], match["prior"])
            if key in files:
                raise ValueError(f"several files for {key}; summarize one run per selector and prior")
            files[key] = path
    selectors = sorted({s for s, _ in files if (s, baseline) in files and (s, variant) in files})
    if not selectors:
        raise ValueError(f"no selector has both {baseline} and {variant} files in {directory}")
    pairs, outcomes = [], {baseline: Counter(), variant: Counter()}
    words_seen = {baseline: Counter(), variant: Counter()}
    for selector in selectors:
        sides = [{r["id"]: r for r in final_rows(read_rows(files[selector, prior])) if "id" in r}
                 for prior in (baseline, variant)]
        for prior, rows in zip((baseline, variant), sides):
            outcomes[prior].update(outcome(r) for r in rows.values())
        for moment in sorted(sides[0].keys() & sides[1].keys()):
            a, b = sides[0][moment], sides[1][moment]
            if a.get("word_limit") != b.get("word_limit"):
                raise ValueError(f"{moment}: word limits differ, so these are not the same inputs")
            texts = complete_text(a), complete_text(b)
            if None in texts:
                continue
            for prior, text in zip((baseline, variant), texts):
                tokens = set(re.findall(r"[a-z]+", text.lower()))
                words_seen[prior].update(w for w in WORDS_TRACKED if w in tokens)
            limit = a.get("word_limit")
            pairs.append({"video_id": a.get("video_id"), "time": a.get("time"), "limit": limit,
                          "baseline": measure(texts[0], limit, ()), "variant": measure(texts[1], limit, ())})
    unique = {}
    for pair in pairs:
        unique.setdefault((pair["video_id"], pair["time"]), pair)
    by_video = {}
    for pair in pairs:
        by_video.setdefault(pair["video_id"], []).append(pair["variant"]["words"] - pair["baseline"]["words"])
    return {
        "baseline": baseline, "variant": variant, "selectors": selectors,
        "outcomes_all_outputs": {prior: dict(sorted(c.items())) for prior, c in outcomes.items()},
        "paired": stats(pairs), "unique_moments": stats(list(unique.values())),
        "by_word_limit": {
            f"{low}-{high}" if high else f"{low}+": stats(
                [p for p in pairs if p["limit"] is not None and p["limit"] >= low and (high is None or p["limit"] <= high)])
            for low, high in BANDS},
        "videos": len(by_video),
        "videos_variant_longer_on_average": sum(sum(d) > 0 for d in by_video.values()),
        "captions_containing_word": {w: {baseline: words_seen[baseline][w], variant: words_seen[variant][w]}
                                     for w in WORDS_TRACKED},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--variant", default="P1")
    parser.add_argument("--baseline", default="P0")
    args = parser.parse_args(argv)
    if not args.generations.is_dir():
        parser.error(f"not a directory: {args.generations}")
    print(json.dumps(summarize(args.generations, args.variant, args.baseline), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
