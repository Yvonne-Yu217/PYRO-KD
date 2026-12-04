"""Unit tests for semantic memory replacing lexical Jaccard repetition."""
from __future__ import annotations

import unittest

from src.selection.information_value import select, similarity as lexical_similarity, utility
from src.selection.semantic_memory import (
    SemanticMemory,
    calibrated_repetition,
    cosine_similarity,
)


class FakeSentenceEncoder:
    """Deterministic unit-vector encoder modeling semantic concepts."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self._vectors = {
            "A woman opens the door": [0.95, 0.20, 0.0],
            "A lady pulls open an entrance": [0.92, 0.24, 0.0],
            "A blue train enters the tunnel": [0.0, 0.10, 0.99],
            "She holds a silver key": [0.15, 0.96, 0.0],
        }

    def encode(self, texts):
        batch = list(texts)
        self.calls.append(batch)
        return [self._vectors[t] for t in batch]


def _cand(cid, event_time, text, importance=3, coverage="none", embedding=None):
    fact = {"text": text, "importance": importance, "coverage": coverage}
    if embedding is not None:
        fact["embedding"] = embedding
    return {"id": cid, "event_time": event_time, "estimated_seconds": 3.0, "facts": [fact]}


class SemanticMemoryTests(unittest.TestCase):
    def test_paraphrase_penalized_more_than_lexical_jaccard(self):
        a = "A woman opens the door"
        b = "A lady pulls open an entrance"
        # Surface lexical overlap misses semantic paraphrase almost completely.
        self.assertEqual(lexical_similarity(a, b), 0.0)

        memory = SemanticMemory(FakeSentenceEncoder())
        selected = [_cand("0", 2.0, a)]
        cand_paraphrase = _cand("1", 8.0, b)
        cand_distinct = _cand("2", 14.0, "A blue train enters the tunnel")

        u_lex = utility(cand_paraphrase, selected, audio_penalty=False, similarity_mode="lexical")
        u_sem = utility(cand_paraphrase, selected, audio_penalty=False, memory=memory, similarity_mode="semantic")
        u_dist = utility(cand_distinct, selected, audio_penalty=False, memory=memory, similarity_mode="semantic")

        self.assertEqual(u_lex, 1.0)
        self.assertLess(u_sem, 0.10)
        self.assertGreater(u_dist, 0.90)

        res = select(
            [_cand("0", 2.0, a), cand_paraphrase, cand_distinct],
            k=2,
            duration=30.0,
            gaps=[(0.0, 30.0)],
            memory=memory,
            similarity_mode="semantic",
        )
        self.assertEqual(res["similarity_mode"], "semantic")
        self.assertEqual([c["id"] for c in res["selected"]], ["0", "2"])

    def test_identical_text_has_zero_marginal_utility(self):
        memory = SemanticMemory(FakeSentenceEncoder())
        selected = [_cand("0", 2.0, "A woman opens the door")]
        dup = _cand("1", 10.0, "A woman opens the door")
        self.assertAlmostEqual(
            utility(dup, selected, audio_penalty=False, memory=memory, similarity_mode="semantic"),
            0.0,
            places=6,
        )

    def test_batch_preload_encodes_unique_strings_once(self):
        encoder = FakeSentenceEncoder()
        memory = SemanticMemory(encoder)
        cands = [
            _cand("0", 2.0, "A woman opens the door"),
            _cand("1", 6.0, "A woman opens the door"),
            _cand("2", 10.0, "A lady pulls open an entrance"),
            _cand("3", 14.0, "A blue train enters the tunnel"),
        ]
        res = select(cands, k=3, duration=60.0, gaps=[(0.0, 60.0)], memory=memory, similarity_mode="semantic")
        self.assertEqual(len(encoder.calls), 1)
        self.assertEqual(len(encoder.calls[0]), 3)
        self.assertEqual(res["realized_k"], 3)

    def test_calibrated_repetition_floor_and_missing_encoder_error(self):
        self.assertEqual(calibrated_repetition(0.25, floor=0.30), 0.0)
        self.assertAlmostEqual(calibrated_repetition(0.65, floor=0.30), 0.5, places=6)
        self.assertAlmostEqual(cosine_similarity([2.0, 0.0], [1.0, 0.0]), 1.0, places=6)

        with self.assertRaises(ValueError):
            calibrated_repetition(0.5, floor=1.0)

        cands = [_cand("0", 2.0, "A woman opens the door"), _cand("1", 8.0, "A blue train enters the tunnel")]
        with self.assertRaisesRegex(ValueError, "SemanticMemory/encoder"):
            select(cands, k=2, duration=30.0, gaps=[(0.0, 30.0)], similarity_mode="semantic")

    def test_precomputed_embeddings_work_without_encoder(self):
        cands = [
            _cand("0", 2.0, "First", embedding=[1.0, 0.0]),
            _cand("1", 8.0, "Paraphrase", embedding=[0.99, 0.05]),
            _cand("2", 14.0, "Different", embedding=[0.0, 1.0]),
        ]
        res = select(cands, k=2, duration=30.0, gaps=[(0.0, 30.0)], similarity_mode="semantic")
        self.assertEqual(res["similarity_mode"], "semantic")
        self.assertEqual([c["id"] for c in res["selected"]], ["0", "2"])


if __name__ == "__main__":
    unittest.main()
