"""File hashing shared by the scripts that record artifact provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path) -> str:
    """Hex SHA-256 of a file's bytes, read in chunks so large videos stay out of memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
