"""Coverage of visual occurrences with a fixed temporal similarity kernel.

Cached importance is a model proxy. This objective does not observe QA labels,
reference AD, subtitles beyond existing audio evidence, or test scores.
"""
import math

import numpy as np

from .semantic_information import SemanticObjective


class OccurrenceObjective(SemanticObjective):
    def __init__(self, candidates, embeddings, *, audio_penalty,
                 weighted=False, seconds=60.0):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("temporal scale must be finite and positive")
        super().__init__(candidates, embeddings, kind="coverage",
                         audio_penalty=audio_penalty)
        times = np.asarray([c["event_time"] for c in candidates], dtype=float)
        if not np.isfinite(times).all():
            raise ValueError("candidate times must be finite")
        self.sim *= np.exp(-np.abs(times[:, None] - times[None, :]) / seconds)
        if weighted:
            self.weights *= np.asarray([c["facts"][0]["importance"] / 3
                                        for c in candidates])
        if candidates:
            self._refresh()
