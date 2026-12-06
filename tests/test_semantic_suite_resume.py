import json
from pathlib import Path
import tempfile
import unittest
from scripts.run_semantic_suite import completed_audio_stage
from scripts.run_semantic_matrix import sha


class SemanticSuiteResumeTests(unittest.TestCase):
    def test_complete_stage_is_reused_but_changed_waveform_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inp = base / 'input.jsonl'; inp.write_text('input')
            directory = base / 'tts'; directory.mkdir()
            wav = directory / 'a.wav'; wav.write_bytes(b'waveform')
            (directory / 'rendered.jsonl').write_text(json.dumps(
                {'tts_audio': str(wav), 'tts_audio_sha256': sha(wav)}) + '\n')
            (directory / 'report.json').write_text(json.dumps({'input_sha256': sha(inp)}))
            self.assertTrue(completed_audio_stage(directory, inp, 'rendered.jsonl'))
            wav.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                completed_audio_stage(directory, inp, 'rendered.jsonl')

    def test_interrupted_stage_is_preserved_without_blocking_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            directory = base / 'tts'; directory.mkdir()
            (directory / 'partial.wav').write_bytes(b'partial')
            self.assertFalse(completed_audio_stage(directory, base / 'unused', 'rendered.jsonl'))
            self.assertFalse(directory.exists())
            preserved = list(base.glob('tts.interrupted-*'))
            self.assertEqual(len(preserved), 1)
            self.assertEqual((preserved[0] / 'partial.wav').read_bytes(), b'partial')


if __name__ == '__main__': unittest.main()
