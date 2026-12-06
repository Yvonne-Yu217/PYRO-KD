"""Two fixed semantic objectives over unchanged, unverified visual descriptions.

Facility location measures coverage of the candidate description distribution.
It is not a ground-truth importance or AD quality metric.
"""
import numpy as np
from .information_value import COVERAGE


class SemanticObjective:
    def __init__(self, candidates, embeddings, *, kind, audio_penalty):
        if kind not in ("novelty", "coverage"):
            raise ValueError("unknown semantic objective")
        self.kind = kind
        self.ids = {c["id"]: i for i, c in enumerate(candidates)}
        if len(self.ids) != len(candidates):
            raise ValueError("duplicate candidate IDs")
        if not candidates:
            self.sim = np.empty((0, 0))
            self.covered = self.gains = self.weights = self.base = np.empty(0)
            return
        vectors = np.asarray([embeddings[c["id"]] for c in candidates], dtype=np.float64)
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("invalid embedding matrix")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("embeddings must have unit norm")
        self.sim = np.clip(vectors @ vectors.T, 0, 1)
        facts = []
        for c in candidates:
            if c.get("error") or len(c.get("facts", [])) != 1:
                raise ValueError("requires exactly one valid cached description per candidate")
            f = c["facts"][0]
            if f.get("importance") not in (1, 2, 3) or not f.get("text", "").strip():
                raise ValueError("invalid cached fact")
            facts.append(f)
        self.weights = np.asarray([1 - COVERAGE[f.get("coverage", "unknown")]
                                   if audio_penalty else 1.0 for f in facts])
        self.base = self.weights * np.asarray([f["importance"] / 3 for f in facts])
        self.covered = np.zeros(len(candidates))
        self._refresh()

    def _refresh(self):
        if self.kind == "novelty":
            self.gains = self.base * (1 - self.covered)
        else:
            # Uniform normalization does not alter the greedy ordering.
            self.gains = (self.weights[:, None] *
                          np.maximum(0, self.sim - self.covered[:, None])).mean(axis=0)

    def score(self, candidate):
        return float(self.gains[self.ids[candidate["id"]]])

    def remember(self, chosen):
        self.covered = np.maximum(self.covered, self.sim[:, self.ids[chosen["id"]]])
        self._refresh()
