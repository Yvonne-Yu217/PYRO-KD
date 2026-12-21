import hashlib
import tempfile
import unittest
from pathlib import Path

from src.utils.hashing import CHUNK_BYTES, sha256_file


class Sha256FileTest(unittest.TestCase):
    def test_matches_hashlib_for_small_empty_and_multi_chunk_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in (
                ("empty", b""),
                ("small", b"pyro"),
                ("multi", b"x" * (CHUNK_BYTES + 17)),
            ):
                path = Path(tmp) / name
                path.write_bytes(data)
                self.assertEqual(sha256_file(path), hashlib.sha256(data).hexdigest())
                self.assertEqual(sha256_file(str(path)), hashlib.sha256(data).hexdigest())

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            sha256_file("/nonexistent/pyro-file")


if __name__ == "__main__":
    unittest.main()
