import json
from pathlib import Path
import tempfile
import unittest
from scripts.reuse_semantic_embeddings import reuse_one, sha, POOLING


class EmbeddingReuseTests(unittest.TestCase):
    def fixture(self, folder):
        source, target = Path(folder) / 'old.npz', Path(folder) / 'new.npz'
        source.write_bytes(b'frozen array fixture')
        binding = {'ids': ['a', 'b'], 'texts_sha256': 'text-hash',
                   'encoder_revision': 'revision', 'pooling': POOLING,
                   'freeze_sha256': 'new-freeze'}
        meta = {**binding, 'freeze_sha256': 'old-freeze', 'array_sha256': sha(source)}
        source.with_suffix('.json').write_text(json.dumps(meta))
        return source, target, binding

    def test_byte_identical_copy_and_verified_resume(self):
        with tempfile.TemporaryDirectory() as d:
            source, target, binding = self.fixture(d)
            reuse_one(source, target, binding, 'old-freeze')
            self.assertEqual(source.read_bytes(), target.read_bytes())
            reuse_one(source, target, binding, 'old-freeze', verify_only=True)

    def test_incompatible_inputs_are_rejected_before_copy(self):
        for key, value in [('ids', ['b', 'a']), ('texts_sha256', 'changed'),
                           ('encoder_revision', 'changed'), ('pooling', 'changed')]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as d:
                source, target, binding = self.fixture(d)
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    reuse_one(source, target, {**binding, key: value}, 'old-freeze')
                self.assertFalse(target.exists())

    def test_corrupted_source_or_old_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            source, target, binding = self.fixture(d)
            with self.assertRaisesRegex(ValueError, 'unbound'):
                reuse_one(source, target, binding, 'wrong-freeze')
            source.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'unbound'):
                reuse_one(source, target, binding, 'old-freeze')
            self.assertFalse(target.exists())

    def test_existing_conflict_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            source, target, binding = self.fixture(d)
            reuse_one(source, target, binding, 'old-freeze')
            target.write_bytes(b'other array')
            with self.assertRaisesRegex(ValueError, 'existing destination'):
                reuse_one(source, target, binding, 'old-freeze')
            self.assertEqual(target.read_bytes(), b'other array')

    def test_verify_only_does_not_create_destination(self):
        with tempfile.TemporaryDirectory() as d:
            source, target, binding = self.fixture(d)
            with self.assertRaisesRegex(ValueError, 'absent'):
                reuse_one(source, target, binding, 'old-freeze', verify_only=True)
            self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()
