"""How much of a generated description the dialogue already says.

For each successful description at time t, dialogue redundancy is the share of
its content words (lowercased, stopwords and very short tokens removed, a
light suffix strip so "runs"/"running" match "run") that also occur in the ASR
transcript within +-window seconds of t. It reads only the transcript and the
generated text, never a selector score, so it can compare selectors fairly.

It is a lexical proxy: a paraphrase is not caught, and a shared name ("John")
counts as redundant even when the description adds new visual detail about
John. Report it next to reference-based metrics, not as a quality score.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

STOPWORDS = frozenset("""
a an the and or but if then than so of to in on at by for with from into onto over under up down out off
is are was were be been being am do does did has have had having it its it's this that these those there
here he she they them his her their him we us our you your i me my mine as not no nor too very can will
just only also while who whom which what when where why how all any each both few more most other some
such own same again further once s t one two
""".split())

_TOKEN = re.compile(r"[a-z][a-z']+")


def stem(word: str) -> str:
    word = word.strip("'")
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> list[str]:
    return [stem(w) for w in _TOKEN.findall(text.lower()) if len(w) > 2 and w not in STOPWORDS]


def transcript_near(segments: Sequence[dict], t: float, window: float) -> str:
    return " ".join(str(s.get("text", "")) for s in segments
                    if float(s["end"]) >= t - window and float(s["start"]) <= t + window)


def dialogue_redundancy(description: str, segments: Sequence[dict], t: float, window: float = 10.0) -> float | None:
    """Share of content words also in nearby dialogue; None when the description has no content words."""
    words = content_words(description)
    if not words:
        return None
    nearby = set(content_words(transcript_near(segments, t, window)))
    return sum(w in nearby for w in words) / len(words)


def summarize(values: Iterable[float | None]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "any_overlap_rate": None}
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 4),
            "any_overlap_rate": round(sum(v > 0 for v in vals) / len(vals), 4)}
