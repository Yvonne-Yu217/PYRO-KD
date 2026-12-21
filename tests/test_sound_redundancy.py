"""Sound-redundancy proxy for generated AD (exploratory)."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_sound_redundancy import main
from src.evaluation.sound_redundancy import LEXICON, mentioned_concepts, sound_redundancy, summarize
from src.selection.soundtrack_residual import AudioTracks, load_config

PAIRS = {"gun": ["Gunshot, gunfire"], "door": ["Door", "Slam"]}
# Tagger frames every 0.5 s; a gunshot at 10.0 s, nothing else.
TIMES = [i * 0.5 for i in range(41)]
TRACKS = AudioTracks(TIMES, {"Gunshot, gunfire": [0.9 if t == 10.0 else 0.01 for t in TIMES],
                             "Door": [0.0] * len(TIMES), "Slam": [0.0] * len(TIMES)})


class SoundRedundancyTests(unittest.TestCase):
    def test_lexicon_covers_exactly_the_sound_paired_concepts(self):
        cfg = load_config()
        self.assertEqual(set(LEXICON), {c["id"] for c in cfg["concepts"] if c["sounds"]})

    def test_mentions_use_stemmed_words(self):
        self.assertEqual(mentioned_concepts("He fired twice and slammed the door."), ["gun", "explosion", "door"])
        self.assertEqual(mentioned_concepts("She smiles at him."), [])

    def test_heard_only_within_window_and_over_threshold(self):
        near = sound_redundancy("He fires a gun.", 11.0, TRACKS, PAIRS, 1.5, 0.2)
        self.assertEqual((near["mentions"], near["heard"], near["redundant"]), (["gun"], ["gun"], True))
        far = sound_redundancy("He fires a gun.", 15.0, TRACKS, PAIRS, 1.5, 0.2)
        self.assertEqual((far["heard"], far["redundant"]), ([], False))
        silent_door = sound_redundancy("A door closes.", 10.0, TRACKS, PAIRS, 1.5, 0.2)
        self.assertEqual((silent_door["mentions"], silent_door["redundant"]), (["door"], False))

    def test_concepts_without_pairs_are_ignored(self):
        self.assertEqual(sound_redundancy("A dog barks.", 10.0, TRACKS, PAIRS, 1.5, 0.2)["mentions"], [])

    def test_summary(self):
        items = [{"mentions": ["gun"], "heard": ["gun"], "redundant": True},
                 {"mentions": ["door"], "heard": [], "redundant": False},
                 {"mentions": [], "heard": [], "redundant": False}]
        self.assertEqual(summarize(items), {"n": 3, "redundant_rate": 0.3333, "mention_rate": 0.6667,
                                            "heard_share": 0.5})
        self.assertIsNone(summarize([])["redundant_rate"])

    def test_script_reads_tagger_and_final_successful_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "v1").mkdir()
            tagger = {"labels": ["Gunshot, gunfire", "Speech"], "times": TIMES,
                      "posteriors": [[0.9 if t == 10.0 else 0.01, 0.5] for t in TIMES]}
            (root / "v1" / "audio_cues.json").write_text(json.dumps({"tagger": tagger}))
            gen = root / "run.jsonl"
            rows = [{"id": "m1", "video_id": "v1", "time": 10.0, "error": "oom"},
                    {"id": "m1", "video_id": "v1", "time": 10.0, "output": "Gunfire erupts. He shoots."},
                    {"id": "m2", "video_id": "v1", "time": 18.0, "output": "He shoots again."},
                    {"id": "m3", "video_id": "v2", "time": 1.0, "output": "A gun."}]
            gen.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            out = root / "out.json"
            self.assertEqual(main(["--cache-root", str(root), "--generations", str(gen), "--out", str(out)]), 0)
            run = json.loads(out.read_text())["runs"]["run"]
            self.assertEqual(run["overall"], {"n": 2, "redundant_rate": 0.5, "mention_rate": 1.0, "heard_share": 0.5})
            self.assertEqual(run["videos_without_tagger"], ["v2"])


if __name__ == "__main__":
    unittest.main()
