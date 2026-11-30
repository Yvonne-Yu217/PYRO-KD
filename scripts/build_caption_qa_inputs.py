#!/usr/bin/env python
"""Prepare whole-video QA inputs answered from text: AD captions, or nothing.

Runs after caption generation. It selects no moments and writes no captions.

--evidence captions  each question gets its video's captions in time order
--evidence none      question and options only (the baseline captions must beat)

Questions come from the same frozen frame-QA input file as the frame condition,
so ids, options and their order are identical. No answer file is opened.

Only finished captions are used. A moment that is missing, or whose last attempt
would be retried at --expected-max-new-tokens (out of memory, or cut off under a
smaller cap), stops the build: rerun the AD runner first. The caption run must
have read the same frame pixels as the frame-QA run (--frame-predictions, with
its .provenance.json beside it). Failed captions (word budget, token limit) are dropped, or with
--over-budget truncate cut to their word limit. A video left with no caption is
recorded and its questions are not written; the evaluators keep every frozen
question in the denominator, so those questions count as incorrect.

    python scripts/build_caption_qa_inputs.py --evidence captions \\
        --frame-inputs U-frames.jsonl --moments U-caption-moments.jsonl --captions U-captions.jsonl \\
        --frame-predictions U-answers.jsonl --expected-model "$MODEL" \\
        --expected-max-side 768 --expected-max-new-tokens 128 --output U-caption-qa.jsonl
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_caption_moments import read_frame_inputs, sha, videos_of  # noqa: E402
from src.evaluation.qa_binding import provenance_path  # noqa: E402
from src.generation.outputs import final_rows, is_success, settled_ids  # noqa: E402
from src.generation.provenance import check_provenance  # noqa: E402
from src.generation.qa import build_qa_prompt  # noqa: E402

QUESTION_FIELDS = ("id", "video_id", "dataset", "split", "question", "options", "duration", "source_sha256",
                   "protocol_status")
SELECTION_FIELDS = ("selector", "selection_condition", "selected_times", "k_requested", "k_realized", "k_shortfall")
REQUIRED_SETTINGS = {"prior": "P0", "audio_context": "none", "temperature": 0.0, "backend": "vlm",
                     "word_budget_retries": 0}


def read_strict(path) -> list[dict]:
    """Every line must parse: a truncated tail means the caption run was interrupted."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def check_caption_run(moments_sha256: str, rows: list[dict], provenance: dict, model: str, max_side: int,
                      window_seconds: float) -> None:
    """The captions must come from these moments under the declared settings."""
    check_provenance(provenance)
    if provenance["input_sha256"] != moments_sha256:
        raise ValueError("captions were not generated from these moments")
    if any(row.get("run_fingerprint") != provenance["run_fingerprint"] for row in rows):
        raise ValueError("caption rows do not match the caption run's provenance")
    expected = {**REQUIRED_SETTINGS, "model_id": model, "max_side": max_side, "span": window_seconds}
    settings = provenance["settings"]
    wrong = {k: settings.get(k) for k, v in expected.items() if settings.get(k) != v}
    if wrong:
        raise ValueError(f"caption settings differ from the protocol: {wrong}; expected "
                         f"{ {k: expected[k] for k in wrong} }")


def check_frames(moments: list[dict], caption_provenance: dict, frame_provenance: dict, frame_inputs_sha256: str,
                 max_side: int) -> None:
    """Captions and frame QA must have read the same frame bytes, at the same size.

    The input file only binds paths, so a JPEG replaced in place would otherwise go unnoticed.
    """
    check_provenance(frame_provenance)
    if frame_provenance["input_sha256"] != frame_inputs_sha256:
        raise ValueError("--frame-predictions are not from a run on these frame-QA inputs")
    if frame_provenance["settings"].get("max_side") != max_side:
        raise ValueError("frame QA used a different frame size")
    for path in sorted({f for m in moments for f in m["frames"]}):
        baseline = frame_provenance["frame_sha256"].get(path)
        if not isinstance(baseline, str) or caption_provenance["frame_sha256"].get(path) != baseline:
            raise ValueError(f"caption and frame-QA runs did not read the same pixels: {path}")


def check_moments(moments: list[dict], moments_sha256: str, report: dict, videos: dict[str, dict],
                  frame_sha256: str) -> None:
    """Every selected time is either a moment or a recorded zero-word skip of this frame-QA file."""
    if report["moments_sha256"] != moments_sha256 or report["frame_inputs_sha256"] != frame_sha256:
        raise ValueError("moments, their report and the frame-QA inputs do not belong together")
    covered = [(m["video_id"], m["time"]) for m in moments]
    covered += [(v["video_id"], s["time"]) for v in report["videos"] for s in v["skipped_moments"]]
    selected = [(v, t) for v, video in videos.items() for t in video["selected_times"]]
    if sorted(covered) != sorted(selected):
        raise ValueError("moments do not cover the selected times of these frame-QA inputs")
    for m in moments:
        video = videos[m["video_id"]]
        per, i = video["frames_per_moment"], video["selected_times"].index(m["time"])
        if m["frames"] != video["frames"][per * i:per * (i + 1)]:
            raise ValueError(f"moment {m['id']} does not use the frame-QA frames")


def caption_text(row: dict, over_budget: str) -> tuple[str | None, str]:
    """(text to show, status) for one settled caption row."""
    text = row.get("output") if isinstance(row.get("output"), str) else ""
    if is_success(row):
        return (text, "used") if text.strip() else (None, "empty_output")
    if row.get("hit_token_limit"):
        return None, "hit_token_limit"
    if row.get("word_limit_exceeded") and over_budget == "truncate":
        return " ".join(text.split()[:row["word_limit"]]), "used_truncated"
    return None, "word_limit_exceeded"


def build_bundles(moments: list[dict], caption_rows: list[dict], max_new_tokens: int,
                  over_budget: str = "drop") -> tuple[dict[str, list[dict]], dict[str, Counter]]:
    """Per video: ordered captions, and the count of each caption status."""
    ids = [m["id"] for m in moments]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate moment ids")
    final = final_rows(caption_rows)
    by_id = {row["id"]: row for row in final}
    if len(by_id) != len(final):
        raise ValueError("duplicate successful captions")
    if set(by_id) - set(ids):
        raise ValueError("captions for unknown moments")
    settled, _ = settled_ids(caption_rows, max_new_tokens, 0.0)  # the runner's own rule, at the planned cap
    unsettled = [i for i in ids if i not in settled]
    if unsettled:
        raise ValueError(f"{len(unsettled)} captions are missing or retryable (first: {unsettled[0]}); "
                         f"finish the caption run at --max-new-tokens {max_new_tokens} first")
    bundles: dict[str, list[dict]] = {}
    statuses: dict[str, Counter] = {}
    for moment in sorted(moments, key=lambda m: (m["video_id"], m["time"], m["id"])):
        row, video = by_id[moment["id"]], moment["video_id"]
        if row.get("video_id") != video or row.get("time") != moment["time"]:
            raise ValueError(f"caption {moment['id']} does not match its moment")
        text, status = caption_text({**row, "word_limit": moment["word_limit"]}, over_budget)
        statuses.setdefault(video, Counter())[status] += 1
        bundles.setdefault(video, [])
        if text is not None:
            bundles[video].append({"time": moment["time"], "text": " ".join(text.split())})
    return bundles, statuses


def question_rows(frame_rows: list[dict], evidence: str, bundles: dict[str, list[dict]] | None = None,
                  source: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(QA input rows, per-question skips), in the frame file's order."""
    out, skipped = [], []
    for frame_row in frame_rows:
        row = {k: frame_row[k] for k in QUESTION_FIELDS if k in frame_row}
        row.update(evidence=evidence, frames=[], frame_times=[], audio_context="none")
        if evidence == "captions":
            captions = (bundles or {}).get(frame_row["video_id"], [])
            if not captions:
                skipped.append({"id": frame_row["id"], "video_id": frame_row["video_id"], "reason": "no_captions"})
                continue
            row.update({k: frame_row[k] for k in SELECTION_FIELDS if k in frame_row})
            row.update(captions=captions, num_captions=len(captions),
                       caption_words=sum(len(c["text"].split()) for c in captions), caption_source=source)
        else:
            row.update(selector="none", selection_condition="question-only")
        build_qa_prompt(row)  # validates, and rejects answer labels
        out.append(row)
    return out, skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evidence", choices=("captions", "none"), required=True)
    p.add_argument("--frame-inputs", type=Path, required=True, help="frozen frame-QA input JSONL")
    p.add_argument("--moments", type=Path, help="from scripts/build_caption_moments.py")
    p.add_argument("--captions", type=Path, help="scripts/run_ad_vlm.py output for those moments")
    p.add_argument("--over-budget", choices=("drop", "truncate"), default="drop")
    p.add_argument("--expected-model", help="model_id the captions must come from")
    p.add_argument("--expected-max-side", type=int, help="frame size the captions must use (match frame QA)")
    p.add_argument("--expected-max-new-tokens", type=int, help="planned caption token cap")
    p.add_argument("--frame-predictions", type=Path, help="frame-QA predictions of the frame baseline")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError("preserve prior QA inputs; use a new output path")
    caption_args = (args.moments, args.captions, args.expected_model, args.expected_max_side, args.expected_max_new_tokens,
                    args.frame_predictions)
    if args.evidence == "captions" and any(a is None for a in caption_args):
        raise ValueError("captions need --moments, --captions, --expected-model, --expected-max-side, "
                         "--expected-max-new-tokens and --frame-predictions")
    if args.evidence == "none" and any(a is not None for a in caption_args):
        raise ValueError("question-only inputs take no caption arguments")

    frame_rows = read_frame_inputs(args.frame_inputs)
    frame_sha = sha(args.frame_inputs)
    bundles = statuses = source = None
    report = {"evidence": args.evidence, "condition": "question-only", "frame_inputs_sha256": frame_sha}
    if args.evidence == "captions":
        videos = videos_of(frame_rows)
        moments = read_strict(args.moments)
        moments_report = json.loads(
            args.moments.with_suffix(args.moments.suffix + ".report.json").read_text(encoding="utf-8"))
        check_moments(moments, sha(args.moments), moments_report, videos, frame_sha)
        caption_rows = read_strict(args.captions)
        provenance = json.loads(
            args.captions.with_suffix(args.captions.suffix + ".provenance.json").read_text(encoding="utf-8"))
        windows = {video["window_seconds"] for video in videos.values()}
        if len(windows) != 1:
            raise ValueError("mixed frame windows")
        check_caption_run(sha(args.moments), caption_rows, provenance, args.expected_model, args.expected_max_side,
                          windows.pop())
        frame_provenance = json.loads(provenance_path(args.frame_predictions).read_text(encoding="utf-8"))
        check_frames(moments, provenance, frame_provenance, frame_sha, args.expected_max_side)
        bundles, statuses = build_bundles(moments, caption_rows, args.expected_max_new_tokens, args.over_budget)
        frame_condition = frame_rows[0]["selection_condition"]
        report.update(condition=f"{frame_condition}-captions", frame_condition=frame_condition,
                      frame_run_fingerprint=frame_provenance["run_fingerprint"],
                      frame_predictions_sha256=sha(args.frame_predictions))
        source = {"moments_sha256": sha(args.moments), "captions_sha256": sha(args.captions),
                  "run_fingerprint": provenance["run_fingerprint"], "model_id": args.expected_model,
                  "prior": provenance["settings"]["prior"], "max_side": args.expected_max_side,
                  "max_new_tokens": args.expected_max_new_tokens,
                  "frame_run_fingerprint": frame_provenance["run_fingerprint"],
                  "over_budget": args.over_budget}
        report.update(caption_source=source, videos=[{
            "video_id": v, "num_selected": len(videos[v]["selected_times"]),
            "num_moments": sum(statuses.get(v, Counter()).values()), "num_captions": len(bundles.get(v, [])),
            "caption_words": sum(len(c["text"].split()) for c in bundles.get(v, [])),
            "caption_status": dict(sorted(statuses.get(v, Counter()).items())),
            "status": "ok" if bundles.get(v) else "no_captions"} for v in sorted(videos)])
    rows, skipped = question_rows(frame_rows, args.evidence, bundles, source)
    if not rows:
        raise ValueError("no answerable questions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    report.update(questions_expected=len(frame_rows), questions_written=len(rows), skipped_questions=skipped,
                  output_sha256=sha(args.output))
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"evidence": args.evidence, "questions": len(rows), "skipped": len(skipped)}))


if __name__ == "__main__":
    main()
