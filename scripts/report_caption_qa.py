#!/usr/bin/env python
"""Summarize QA accuracy by evidence, with caption coverage next to it.

Selectors can end up with different numbers of captions, so accuracy is shown
with caption counts and words, and by caption-count tercile. The terciles are
descriptive: they are not a controlled comparison. Uses scored reports from
evaluate_egoschema_qa.py / evaluate_video_mme_qa.py; opens no answer file.
Each report must be bound to its QA inputs and to the current prediction file (its
.provenance.json is read from beside it).

    python scripts/report_caption_qa.py --condition U-captions U-cap.evaluation.json U-caption-qa.jsonl.report.json \\
        U-captions-answers.jsonl --output summary
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.qa_binding import check_binding, load_binding  # noqa: E402
from src.evaluation.stats import bootstrap_mean_ci  # noqa: E402


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def summarize(name: str, evaluation: dict, inputs: dict, provenance: dict, predictions_sha256: str, resamples: int = 10000, seed: int = 0) -> dict:
    check_binding(name, evaluation, inputs, provenance, predictions_sha256)
    if len(evaluation["rows"]) != evaluation["expected"]:
        raise ValueError(f"{name}: incomplete evaluation rows")
    by_video: dict[str, list[float]] = {}
    skipped = {s["id"]: s["video_id"] for s in inputs["skipped_questions"]}
    for row in evaluation["rows"]:
        # A missing EgoSchema prediction has no recorded video; the question id is the video id there.
        video = skipped.get(row["id"], row["video_id"])
        by_video.setdefault(video, []).append(float(row["correct"]))
    per_video = {v: mean(values) for v, values in by_video.items()}
    out = {"condition": name, "evidence": inputs["evidence"], "correct": evaluation["correct"],
           "expected": evaluation["expected"], "accuracy": evaluation["accuracy"],
           "video_mean_accuracy": bootstrap_mean_ci(list(per_video.values()), resamples, seed),
           "status_counts": evaluation["status_counts"], "skipped_questions": len(skipped)}
    if inputs["evidence"] == "captions":
        videos = {v["video_id"]: v for v in inputs["videos"]}
        if set(videos) != set(per_video):
            raise ValueError(f"{name}: evaluation and QA inputs cover different videos")
        statuses: dict[str, int] = {}
        for v in videos.values():
            for key, n in v["caption_status"].items():
                statuses[key] = statuses.get(key, 0) + n
        ordered = sorted(videos, key=lambda v: (videos[v]["num_captions"], v))
        thirds = [ordered[len(ordered) * i // 3:len(ordered) * (i + 1) // 3] for i in range(3)]
        out.update(
            over_budget=inputs["caption_source"]["over_budget"], caption_status=dict(sorted(statuses.items())),
            mean_captions_per_video=mean(v["num_captions"] for v in videos.values()),
            mean_words_per_video=mean(v["caption_words"] for v in videos.values()),
            videos_without_captions=sum(v["num_captions"] == 0 for v in videos.values()),
            by_caption_count=[{"videos": len(t), "min_captions": videos[t[0]]["num_captions"],
                               "max_captions": videos[t[-1]]["num_captions"],
                               "video_mean_accuracy": mean(per_video[v] for v in t)} for t in thirds if t])
    return out


def markdown(rows: list[dict]) -> str:
    def num(x, digits=3):
        return "—" if x is None else f"{x:.{digits}f}"
    lines = ["# Caption QA summary", "",
             "Every frozen question is in the denominator; skipped, invalid and failed answers count incorrect. "
             "Intervals are pointwise 95% bootstrap over videos. Caption counts differ between selectors, so selector "
             "differences are not differences at equal caption budget.", "",
             "| Condition | Evidence | Correct / expected | Accuracy | Video-mean 95% CI | Captions / video | Words / video | Skipped |",
             "|---|---|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        ci = r["video_mean_accuracy"]
        lines.append(f"| {r['condition']} | {r['evidence']} | {r['correct']}/{r['expected']} | {num(r['accuracy'])} | "
                     f"[{num(ci['ci_low'])}, {num(ci['ci_high'])}] | {num(r.get('mean_captions_per_video'), 1)} | "
                     f"{num(r.get('mean_words_per_video'), 1)} | {r['skipped_questions']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", nargs=4, action="append", required=True,
                   metavar=("NAME", "EVALUATION", "INPUT_REPORT", "PREDICTIONS"))
    p.add_argument("--output", type=Path, required=True, help="output stem: writes <stem>.json and <stem>.md")
    args = p.parse_args()
    names = [c[0] for c in args.condition]
    if len(set(names)) != len(names):
        raise ValueError("unique condition names required")
    targets = [Path(f"{args.output}.json"), Path(f"{args.output}.md")]
    if any(t.exists() for t in targets):
        raise FileExistsError("preserve previous summary; use a new output path")
    rows = []
    for name, evaluation, inputs, predictions in args.condition:
        rows.append(summarize(name, json.loads(Path(evaluation).read_text(encoding="utf-8")),
                              *load_binding(inputs, predictions)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    targets[1].write_text(markdown(rows), encoding="utf-8")
    print(markdown(rows))


if __name__ == "__main__":
    main()
