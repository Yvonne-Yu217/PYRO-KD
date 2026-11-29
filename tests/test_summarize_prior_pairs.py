import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_prior_pairs import summarize  # noqa: E402


def row(moment, text, limit, time=1.0, **extra):
    return {"id": moment, "video_id": "v", "time": time, "word_limit": limit, "output": text, **extra}


def write(directory, selector, prior, rows):
    path = Path(directory) / f"ad-{selector}-{prior}-qwen-tl1-abc123.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class SummaryTests(unittest.TestCase):
    def test_pools_selectors_bands_and_deduplicates_shared_moments(self):
        with tempfile.TemporaryDirectory() as tmp:
            for selector in ("U", "A_cue"):  # both selectors picked the same video and time
                write(tmp, selector, "P0", [row("a", "Man sits.", 4), row("b", "Dog runs.", 70, 2.0),
                                            row("c", "x", 9, 3.0, hit_token_limit=True, error="cut")])
                write(tmp, selector, "P1", [
                    row("a", "Man sits in a dark room.", 4, error="word_limit_exceeded"),
                    row("b", "Dog runs in the background.", 70, 2.0), row("c", "A cat.", 9, 3.0)])
            result = summarize(Path(tmp))
        self.assertEqual(result["selectors"], ["A_cue", "U"])
        self.assertEqual((result["paired"]["n"], result["unique_moments"]["n"]), (4, 2))
        self.assertEqual(result["outcomes_all_outputs"]["P0"], {"token_limit": 2, "valid": 4})
        self.assertEqual(result["outcomes_all_outputs"]["P1"], {"over_budget": 2, "valid": 4})
        self.assertEqual(result["by_word_limit"]["1-8"]["variant"]["over_budget"], 2)
        self.assertEqual(result["by_word_limit"]["61+"]["total_word_increase"], 6)
        self.assertEqual(result["captions_containing_word"]["background"], {"P0": 0, "P1": 2})

    def test_refuses_ambiguous_runs_and_different_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(tmp, "U", "P0", [row("a", "x", 4)])
            with self.assertRaisesRegex(ValueError, "no selector has both"):
                summarize(Path(tmp))
            write(tmp, "U", "P1", [row("a", "y", 5)])
            with self.assertRaisesRegex(ValueError, "word limits differ"):
                summarize(Path(tmp))
            (Path(tmp) / "ad-U-P1-qwen-tl1-def456.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "several files"):
                summarize(Path(tmp))


if __name__ == "__main__":
    unittest.main()
