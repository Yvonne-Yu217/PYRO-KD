#!/usr/bin/env python
"""Turn a frozen frame-QA input file into AD moments, one per selected time.

Caption QA must describe exactly the moments and frames that frame QA used, so
nothing is selected here: each video's `selected_times` and 4-frame windows are
copied from the frame-QA rows. scripts/run_ad_vlm.py then writes the captions.

Word budget (--word-budget):
    vad         floor(gap * 3) from current VAD features in --cache-dir;
                zero-word moments are skipped and reported (Video-MME)
    no-audio    every moment gets the unknown-gap fallback of 15 words, or
                --fallback-words (EgoSchema, which has no audio)

    python scripts/build_caption_moments.py --frame-inputs egoschema-heldout-U-v1.jsonl \\
        --word-budget no-audio --output egoschema-heldout-U-caption-moments.jsonl

Questions, options and answers are never written to the output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.prompts import DEFAULT_WORD_LIMIT, WORD_BUDGET_RULE, word_limit_for_gap  # noqa: E402
from src.generation.qa import evidence_of, reject_labels  # noqa: E402

VIDEO_FIELDS = ("video_id", "dataset", "split", "selector", "selection_condition", "selected_times", "frames",
                "frame_times", "k_requested", "k_shortfall", "duration", "frames_per_moment", "window_seconds")


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_frame_inputs(path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("nonempty frame-QA inputs with unique question ids required")
    for row in rows:
        reject_labels(row)
        if evidence_of(row) != "frames" or row.get("audio_context", "none") != "none":
            raise ValueError("caption moments come from frame-QA inputs without audio context")
    for key in ("dataset", "split", "selection_condition"):
        if len({row.get(key) for row in rows}) != 1:
            raise ValueError(f"mixed {key} in frame-QA inputs")
    return rows


def videos_of(rows) -> dict[str, dict]:
    """One selection per video. Questions about the same video must share it."""
    videos: dict[str, dict] = {}
    for row in rows:
        video = {key: row.get(key) for key in VIDEO_FIELDS}
        if videos.setdefault(row["video_id"], video) != video:
            raise ValueError(f"questions for {row['video_id']} disagree about the selected moments")
    for video_id, video in videos.items():
        times, per = video["selected_times"], video["frames_per_moment"]
        if len(video["frames"]) != per * len(times) or len(video["frame_times"]) != len(video["frames"]):
            raise ValueError(f"{video_id}: {per} frames per selected time required")
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError(f"{video_id}: selected times must be strictly increasing")
    return videos


def vad_speech(cache_dir: Path, video_id: str):
    from src.utils.audio_features import load_current_features, speech_of
    from src.utils.media import load_manifest

    cache = Path(cache_dir) / video_id
    features, reason = load_current_features(cache, load_manifest(cache))
    if features is None:
        raise ValueError(f"{video_id}: no current VAD features ({reason})")
    return speech_of(features)


def build_moments(videos: dict[str, dict], frame_inputs_sha256: str, speech_for=None,
                  fallback_words: int = DEFAULT_WORD_LIMIT) -> tuple[list[dict], list[dict]]:
    """(moment rows for run_ad_vlm, per-video report). speech_for=None means silent video."""
    from src.utils.audio_features import available_gap

    rows, report = [], []
    for video_id in sorted(videos):
        video = videos[video_id]
        speech = speech_for(video_id) if speech_for else None
        per, skipped, written = video["frames_per_moment"], [], 0
        for i, t in enumerate(video["selected_times"]):
            gap = available_gap(t, speech, video["duration"]) if speech is not None else None
            limit = word_limit_for_gap(gap) if gap is not None else fallback_words
            if limit <= 0:
                skipped.append({"time": t, "gap_seconds": gap, "status": "not_safely_speakable"})
                continue
            window = slice(per * i, per * (i + 1))
            rows.append({
                "id": f"{video_id}_{video['selection_condition']}_{i:03d}", "video_id": video_id,
                "dataset": video["dataset"], "split": video["split"], "selector": video["selector"],
                "selection_condition": video["selection_condition"], "time": t,
                "frames": video["frames"][window], "frame_times": video["frame_times"][window],
                "transcript": "", "k_requested": video["k_requested"], "k_shortfall": video["k_shortfall"],
                "word_limit": limit, "gap_seconds": gap,
                "word_budget_rule": WORD_BUDGET_RULE if gap is not None else "unknown-gap",
                "frame_inputs_sha256": frame_inputs_sha256,
            })
            written += 1
        report.append({"video_id": video_id, "num_selected": len(video["selected_times"]), "num_written": written,
                       "skipped_moments": skipped})
    return rows, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frame-inputs", type=Path, required=True)
    p.add_argument("--word-budget", choices=("vad", "no-audio"), required=True)
    p.add_argument("--cache-dir", type=Path, help="media cache root with audio_features.json; required for vad")
    p.add_argument("--fallback-words", type=int, default=DEFAULT_WORD_LIMIT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError("preserve prior caption moments; use a new output path")
    if args.fallback_words < 1:
        raise ValueError("--fallback-words must be positive")
    rows = read_frame_inputs(args.frame_inputs)
    silent = args.word_budget == "no-audio"
    if silent != (rows[0]["dataset"] == "egoschema"):
        raise ValueError("no-audio budgets are for the silent EgoSchema clips; other datasets need --word-budget vad")
    if not silent and args.cache_dir is None:
        raise ValueError("--cache-dir is required with --word-budget vad")
    if not silent and args.fallback_words != DEFAULT_WORD_LIMIT:
        raise ValueError("--fallback-words only applies to --word-budget no-audio")
    source = sha(args.frame_inputs)
    moments, report = build_moments(
        videos_of(rows), source, None if silent else (lambda v: vad_speech(args.cache_dir, v)), args.fallback_words)
    if not moments:
        raise ValueError("no speakable moments")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in moments:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump({"frame_inputs_sha256": source, "moments_sha256": sha(args.output), "word_budget": args.word_budget,
                   "fallback_words": args.fallback_words if silent else None, "videos": report}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"videos": len(report), "moments": len(moments),
                      "zero_word_moments_skipped": sum(len(r["skipped_moments"]) for r in report)}))


if __name__ == "__main__":
    main()
