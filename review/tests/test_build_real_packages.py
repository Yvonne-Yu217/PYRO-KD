import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_real_packages as builder
from review_tool import dump, load


class BuildTests(unittest.TestCase):
    def test_verified_resume_checks_inputs_and_media(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source.mp4'
            source.write_bytes(b'synthetic source')
            clip = {'clip_id': 'fixture', 'movie_id': 'fixture', 'original': str(source), 'narrations': {}}

            def fake_render(inputs, output):
                output.mkdir()
                target = output / 'version.mp4'
                target.write_bytes(b'synthetic composite')
                dump(output / 'clips.json', {'clips': [{**clip, 'variants': {'AV_P0': str(target)}}]})

            with patch.object(builder, 'render', side_effect=fake_render) as render, patch.object(builder.subprocess, 'run') as decode:
                first = builder.render_one((clip, str(root / 'work')))
                self.assertEqual(decode.call_count, 2)
                self.assertEqual(builder.render_one((clip, str(root / 'work'))), first)
                self.assertEqual(render.call_count, 1)
                with self.assertRaisesRegex(ValueError, 'Input changed'):
                    builder.render_one(({**clip, 'movie_id': 'different'}, str(root / 'work')))
                Path(first['variants']['AV_P0']).write_bytes(b'corrupted')
                with self.assertRaisesRegex(ValueError, 'media changed'):
                    builder.render_one((clip, str(root / 'work')))

    def test_partial_render_is_not_silently_reused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'fixture' / 'rendered').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'Incomplete render'):
                builder.render_one(({'clip_id': 'fixture'}, str(root)))


if __name__ == '__main__':
    unittest.main()
