"""Lightweight semantic embedding memory for non-redundant fact selection.

Replaces surface lexical Jaccard overlap with cosine similarity over dense
sentence embeddings (e.g., SentenceTransformer), capturing paraphrases while
keeping core vector math dependency-free for deterministic testing.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Protocol, runtime_checkable

DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@runtime_checkable
class TextEncoder(Protocol):
    """Protocol matching a batch sentence encoder."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Encode texts into embedding vectors in input order."""
        ...


def unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    """Validate and L2-normalize a finite, non-zero embedding vector."""
    floats = [float(v) for v in values]
    if not floats or not all(math.isfinite(v) for v in floats):
        raise ValueError("embeddings must be non-empty finite vectors")
    norm = math.hypot(*floats)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("embeddings must have positive finite norm")
    return tuple(v / norm for v in floats)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1.0, 1.0] between two vectors."""
    va = unit_vector(a)
    vb = unit_vector(b)
    if len(va) != len(vb):
        raise ValueError(f"embedding dimension mismatch: {len(va)} vs {len(vb)}")
    dot = math.fsum(x * y for x, y in zip(va, vb))
    return max(-1.0, min(1.0, dot))


def calibrated_repetition(raw_cosine: float, floor: float = 0.0) -> float:
    """Map raw cosine similarity onto a bounded [0.0, 1.0] repetition penalty.

    Similarities at or below `floor` incur zero repetition penalty; values
    above `floor` scale linearly to 1.0 at cosine 1.0.
    """
    if isinstance(floor, bool) or not math.isfinite(floor) or not 0.0 <= floor < 1.0:
        raise ValueError("similarity floor must be finite and in [0.0, 1.0)")
    if not math.isfinite(raw_cosine):
        raise ValueError("cosine similarity must be finite")
    positive = max(0.0, min(1.0, float(raw_cosine)))
    if positive <= floor:
        return 0.0
    return max(0.0, min(1.0, (positive - floor) / (1.0 - floor)))


class SentenceTransformerEncoder:
    """Lazy SentenceTransformer wrapper for local semantic encoding."""

    def __init__(
        self,
        model_name: str = DEFAULT_SEMANTIC_MODEL,
        device: str | None = None,
        local_files_only: bool = False,
        eager: bool = False,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_id = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._model = None
        if eager:
            self._load()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_id,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        model = self._load()
        vectors = model.encode(
            items,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]


class SemanticMemory:
    """Caches normalized text embeddings and scores semantic redundancy."""

    def __init__(
        self,
        encoder: TextEncoder | None = None,
        similarity_floor: float = 0.0,
    ) -> None:
        if isinstance(similarity_floor, bool) or not math.isfinite(similarity_floor) or not 0.0 <= similarity_floor < 1.0:
            raise ValueError("similarity_floor must be finite and in [0.0, 1.0)")
        self.encoder = encoder
        self.similarity_floor = float(similarity_floor)
        self._cache: dict[str, tuple[float, ...]] = {}

    def preload(self, texts: Iterable[str]) -> None:
        """Batch-encode all uncached non-empty texts in a single encoder call."""
        missing: list[str] = []
        seen: set[str] = set()
        for raw in texts:
            if not isinstance(raw, str) or not raw.strip():
                continue
            if raw not in self._cache and raw not in seen:
                seen.add(raw)
                missing.append(raw)
        if not missing:
            return
        if self.encoder is None:
            raise ValueError("SemanticMemory cannot preload uncached texts without an encoder")
        vectors = self.encoder.encode(missing)
        if len(vectors) != len(missing):
            raise ValueError(
                f"encoder returned {len(vectors)} embeddings for {len(missing)} texts"
            )
        for text, vec in zip(missing, vectors):
            self._cache[text] = unit_vector(vec)

    def register(self, text: str, embedding: Sequence[float]) -> None:
        """Store a precomputed embedding for exact text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        self._cache[text] = unit_vector(embedding)

    def embedding_for(
        self,
        text: str,
        precomputed: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Return normalized embedding for text, raising if unavailable."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if precomputed is not None:
            vec = unit_vector(precomputed)
            self._cache[text] = vec
            return vec
        if text in self._cache:
            return self._cache[text]
        if self.encoder is None:
            raise ValueError(
                "no precomputed embedding or encoder available for semantic similarity"
            )
        vectors = self.encoder.encode([text])
        if len(vectors) != 1:
            raise ValueError(f"encoder returned {len(vectors)} embeddings for 1 text")
        vec = unit_vector(vectors[0])
        self._cache[text] = vec
        return vec

    def similarity(
        self,
        text_a: str,
        text_b: str,
        emb_a: Sequence[float] | None = None,
        emb_b: Sequence[float] | None = None,
    ) -> float:
        """Calibrated semantic similarity in [0.0, 1.0]."""
        va = self.embedding_for(text_a, emb_a)
        vb = self.embedding_for(text_b, emb_b)
        return calibrated_repetition(cosine_similarity(va, vb), self.similarity_floor)
