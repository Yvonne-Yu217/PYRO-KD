import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.redirect_cue_source import redirect

OLD = "/unreadable/speech.json"


class RedirectCueSourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.copy = self.root / "speech.json"
        self.copy.write_bytes(b"cues")
        self.video = self.root / "bridge" / "a"
        (self.video / "frames").mkdir(parents=True)
        self.record = {"bridge_sources": {OLD: hashlib.sha256(b"cues").hexdigest(), "/other": "x"}}
        (self.video / "audio_cues.json").write_text(json.dumps(self.record))

    def test_repoints_only_the_named_source_and_leaves_the_original(self):
        out = self.root / "out"
        self.assertEqual(redirect(self.root / "bridge", out, OLD, self.copy), ["a"])
        sources = json.loads((out / "a" / "audio_cues.json").read_text())["bridge_sources"]
        self.assertEqual(sources, {str(self.copy): self.record["bridge_sources"][OLD], "/other": "x"})
        self.assertTrue((out / "a" / "frames").is_symlink())
        self.assertEqual(json.loads((self.video / "audio_cues.json").read_text()), self.record)

    def test_a_different_copy_writes_nothing(self):
        self.copy.write_bytes(b"regenerated")
        with self.assertRaisesRegex(ValueError, "recorded"):
            redirect(self.root / "bridge", self.root / "out", OLD, self.copy)
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
