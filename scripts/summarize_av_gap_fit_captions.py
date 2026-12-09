#!/usr/bin/env python
"""Count caption failures for the dev-only AV gap-fit test (docs/AV_GAP_FIT_CAPTION_PLAN.md).

    python scripts/summarize_av_gap_fit_captions.py --run RUN_DIR --pilot PILOT_DIR --out OUT_DIR

RUN_DIR and PILOT_DIR each hold generations/*.jsonl. A failure is a final row with an
error or an over-budget caption. Writes per-moment.csv (no caption or transcript text)
and summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ARMS = ("AV", "AV_gf05")
PRIORS = ("P0", "P1")


def final_rows(directory: Path, arm: str, prior: str) -> dict[tuple, dict]:
    files = list((directory / "generations").glob(f"ad-{arm}-{prior}-*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"{directory}: expected one {arm} {prior} file, found {len(files)}")
    rows: dict[str, dict] = {}
    for line in files[0].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in rows or rows[row["id"]].get("error"):
            rows[row["id"]] = row
    return {(r["video_id"], round(r["time"], 3)): r for r in rows.values()}


def failed(row: dict) -> bool:
    return bool(row.get("error")) or bool(row.get("over_budget"))


def counts(rows) -> dict:
    rows = list(rows)
    tight = [r for r in rows if r["word_limit"] < 6]
    return {
        "n": len(rows), "failed": sum(map(failed, rows)),
        "over_budget": sum(bool(r.get("over_budget")) for r in rows),
        "truncated": sum(bool(r.get("truncated")) for r in rows),
        "other_errors": sum(bool(r.get("error")) and not r["error"].startswith("word_budget") for r in rows),
        "tight": len(tight), "tight_failed": sum(map(failed, tight)),
    }


def summarize(run: Path, pilot: Path) -> tuple[dict, list[dict]]:
    summary, table = {}, []
    for prior in PRIORS:
        arms = {arm: final_rows(run, arm, prior) for arm in ARMS}
        off, on = arms["AV"], arms["AV_gf05"]
        before = final_rows(pilot, "AV", prior)
        shared, dropped, added = off.keys() & on.keys(), off.keys() - on.keys(), on.keys() - off.keys()
        videos = sorted({k[0] for k in off} | {k[0] for k in on})
        diff = [sum(failed(r) for k, r in on.items() if k[0] == v)
                - sum(failed(r) for k, r in off.items() if k[0] == v) for v in videos]
        summary[prior] = {
            "gap_fit_0.0": counts(off.values()), "gap_fit_0.5": counts(on.values()),
            "shared_moments": len(shared),
            "shared_identical_text": sum(off[k]["model_output"] == on[k]["model_output"] for k in shared),
            "dropped": counts(off[k] for k in dropped), "added": counts(on[k] for k in added),
            "clips_fewer_same_more_failures": [sum(d < 0 for d in diff), sum(d == 0 for d in diff), sum(d > 0 for d in diff)],
            "pilot_control": {
                "same_moments": before.keys() == off.keys(),
                "identical_text": sum(before[k]["model_output"] == off[k]["model_output"] for k in off.keys() & before.keys()),
                "pilot_failed": sum(map(failed, before.values())),
                "moments_whose_failure_changed": sum(failed(before[k]) != failed(off[k]) for k in off.keys() & before.keys()),
            },
        }
        for arm, rows in arms.items():
            for key, r in sorted(rows.items()):
                table.append({"prior": prior, "arm": arm, "video_id": key[0], "time": key[1],
                              "in_both_arms": key in shared, "word_limit": r["word_limit"], "words": r.get("words"),
                              "over_budget": bool(r.get("over_budget")), "error": r.get("error") or ""})
    return summary, table


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    summary, table = summarize(args.run, args.pilot)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "per-moment.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
