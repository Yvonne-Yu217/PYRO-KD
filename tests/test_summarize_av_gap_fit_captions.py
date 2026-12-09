import json
from pathlib import Path
import tempfile
import unittest

from scripts.summarize_av_gap_fit_captions import summarize


def row(rid, time, limit=10, over=False, error=None, text="x"):
    return {"id": rid, "video_id": "v", "time": time, "word_limit": limit, "words": limit + over,
            "over_budget": over, "error": error, "model_output": text}


def write(root: Path, arm: str, rows: list[dict]):
    (root / "generations").mkdir(parents=True, exist_ok=True)
    for prior in ("P0", "P1"):
        (root / "generations" / f"ad-{arm}-{prior}-h.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class SummaryTest(unittest.TestCase):
    def test_splits_dropped_added_and_prefers_a_later_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, pilot = Path(tmp) / "run", Path(tmp) / "pilot"
            shared = row("a", 1.0)
            off = [row("a", 1.0, error="boom"), shared, row("b", 2.0, limit=3, over=True, error="word_budget: x")]
            write(run, "AV", off)
            write(run, "AV_gf05", [shared, row("c", 3.0)])
            write(pilot, "AV", [shared, row("b", 2.0, limit=3, text="y")])
            summary, table = summarize(run, pilot)
        p0 = summary["P0"]
        self.assertEqual((p0["gap_fit_0.0"]["failed"], p0["gap_fit_0.5"]["failed"]), (1, 0))
        self.assertEqual((p0["dropped"]["failed"], p0["added"]["failed"], p0["shared_moments"]), (1, 0, 1))
        self.assertEqual(p0["clips_fewer_same_more_failures"], [1, 0, 0])
        self.assertEqual(p0["pilot_control"]["moments_whose_failure_changed"], 1)
        self.assertEqual(len(table), 8)


if __name__ == "__main__":
    unittest.main()
