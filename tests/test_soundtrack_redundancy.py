"""Dialogue-redundancy proxy for generated AD."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_soundtrack_redundancy import main
from src.evaluation.soundtrack_redundancy import content_words, dialogue_redundancy, summarize

SEGS = [{"start": 0.0, "end": 4.0, "text": "Grab the keys, we're leaving now."},
        {"start": 30.0, "end": 33.0, "text": "Nice weather."}]


class RedundancyTests(unittest.TestCase):
    def test_content_words_drop_stopwords_and_stem(self):
        self.assertEqual(content_words("She is running to the cars"), ["runn", "car"])

    def test_overlap_within_window_only(self):
        self.assertEqual(dialogue_redundancy("He grabs the keys.", SEGS, 6.0), 1.0)
        self.assertEqual(dialogue_redundancy("He grabs the keys.", SEGS, 20.0), 0.0)
        self.assertEqual(dialogue_redundancy("A red door opens.", SEGS, 2.0), 0.0)

    def test_no_content_words_is_none(self):
        self.assertIsNone(dialogue_redundancy("It is.", SEGS, 2.0))
        self.assertEqual(summarize([None])["n"], 0)

    def test_script_uses_final_successful_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "v1").mkdir()
            (root / "v1" / "audio_cues.json").write_text(json.dumps({"asr": {"segments": SEGS}}))
            gen = root / "run.jsonl"
            rows = [{"id": "m1", "video_id": "v1", "time": 5.0, "error": "oom"},
                    {"id": "m1", "video_id": "v1", "time": 5.0, "output": "He grabs keys."},
                    {"id": "m2", "video_id": "v2", "time": 1.0, "output": "A dog."}]
            gen.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            out = root / "out.json"
            self.assertEqual(main(["--cache-root", str(root), "--generations", str(gen), "--out", str(out)]), 0)
            report = json.loads(out.read_text())["runs"]["run"]
            self.assertEqual(report["overall"]["n"], 1)
            self.assertEqual(report["overall"]["mean"], 1.0)
            self.assertEqual(report["videos_without_asr"], ["v2"])


if __name__ == "__main__":
    unittest.main()
