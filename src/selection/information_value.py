"""Label-free fact utility and common AD scheduling. No dataset references enter here.

Scores are model proxies, not probabilities. V and AV differ only in the explicit
audio-coverage penalty. QA bypasses the speech scheduler entirely.
"""
from __future__ import annotations

import math
import re

from src.selection.raw_audio_coverage import raw_audio_coverage_from_vectors
from src.selection.semantic_memory import calibrated_repetition, cosine_similarity

COVERAGE = {"none": 0.0, "partial": 0.5, "full": 1.0, "unknown": 0.0}
STOP = set("a an the is are of in on to and with his her their this that it he she they".split())
SIMILARITY_MODES = ("auto", "semantic", "lexical")
AUDIO_MODES = ("hybrid", "raw", "discrete")


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower())) - STOP


def similarity(a, b):
    x, y = tokens(a), tokens(b)
    return len(x & y) / len(x | y) if x and y else 0.0


lexical_similarity = similarity


def validate_facts(value):
    # Qwen can emit the requested array without the outer object. This is a
    # schema-equivalent serialization, not a semantic repair or text extraction.
    facts = value if isinstance(value, list) else value.get("facts") if isinstance(value, dict) else None
    if not isinstance(facts, list) or not 1 <= len(facts) <= 3:
        raise ValueError("expected one to three facts")
    for f in facts:
        if not isinstance(f, dict) or not isinstance(f.get("text"), str) or not f["text"].strip():
            raise ValueError("missing fact text")
        if type(f.get("importance")) is not int or f["importance"] not in (1, 2, 3):
            raise ValueError("importance must be 1, 2 or 3")
    return facts


def validate_coverage(value, n):
    labels = value if isinstance(value, list) else value.get("coverage") if isinstance(value, dict) else None
    if not isinstance(labels, list) or len(labels) != n or any(x not in COVERAGE for x in labels):
        raise ValueError("one coverage label required per fact")
    return labels


def coverage_penalty(
    fact,
    candidate=None,
    *,
    audio_mode="hybrid",
    audio_weight=1.0,
    raw_sim_low=0.20,
    raw_sim_high=0.45,
    silence_db=-50.0,
):
    """Combine discrete ASR/tag coverage with continuous raw acoustic redundancy."""
    if audio_mode not in AUDIO_MODES:
        raise ValueError(f"unknown audio_mode {audio_mode!r}; expected one of {AUDIO_MODES}")
    if isinstance(audio_weight, bool) or not math.isfinite(audio_weight) or audio_weight < 0:
        raise ValueError("audio_weight must be finite and non-negative")

    raw_cov = fact.get("coverage", "unknown")
    if isinstance(raw_cov, str):
        if raw_cov not in COVERAGE:
            raise ValueError(f"invalid coverage label: {raw_cov!r}")
        c_discrete = COVERAGE[raw_cov]
    elif not isinstance(raw_cov, bool) and isinstance(raw_cov, (int, float)) and math.isfinite(raw_cov) and 0.0 <= raw_cov <= 1.0:
        c_discrete = float(raw_cov)
    else:
        raise ValueError(f"invalid coverage value: {raw_cov!r}")

    c_raw = None
    if fact.get("raw_audio_coverage") is not None:
        val = fact["raw_audio_coverage"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"invalid raw_audio_coverage: {val!r}")
        c_raw = max(0.0, min(1.0, float(val)))
    elif (
        candidate is not None
        and isinstance(candidate.get("raw_audio"), dict)
        and "embedding" in candidate["raw_audio"]
        and fact.get("audio_text_embedding") is not None
    ):
        scored = raw_audio_coverage_from_vectors(
            candidate["raw_audio"]["embedding"],
            fact["audio_text_embedding"],
            rms_db=float(candidate["raw_audio"].get("rms_db", -20.0)),
            sim_low=raw_sim_low,
            sim_high=raw_sim_high,
            silence_db=silence_db,
        )
        c_raw = float(scored["raw_audio_coverage"])

    if audio_mode == "discrete":
        return c_discrete
    scaled_raw = min(1.0, max(0.0, float(audio_weight) * c_raw)) if c_raw is not None else None
    if audio_mode == "raw":
        return scaled_raw if scaled_raw is not None else 0.0
    return max(c_discrete, scaled_raw) if scaled_raw is not None else c_discrete


def utility(
    candidate,
    selected,
    audio_penalty=True,
    *,
    memory=None,
    similarity_mode="auto",
    audio_mode="hybrid",
    audio_weight=1.0,
    raw_sim_low=0.20,
    raw_sim_high=0.45,
    silence_db=-50.0,
):
    """Discount repeated fact wording/meaning using global selected-event memory."""
    if similarity_mode not in SIMILARITY_MODES:
        raise ValueError(f"unknown similarity_mode {similarity_mode!r}; expected one of {SIMILARITY_MODES}")
    if audio_mode not in AUDIO_MODES:
        raise ValueError(f"unknown audio_mode {audio_mode!r}; expected one of {AUDIO_MODES}")

    old = [(f["text"], f.get("embedding")) for row in selected for f in row.get("facts", [])]
    terms = []
    for f in candidate.get("facts", []):
        coverage = (
            coverage_penalty(
                f,
                candidate,
                audio_mode=audio_mode,
                audio_weight=audio_weight,
                raw_sim_low=raw_sim_low,
                raw_sim_high=raw_sim_high,
                silence_db=silence_db,
            )
            if audio_penalty
            else 0.0
        )
        if not old:
            duplicate = 0.0
        elif similarity_mode == "lexical":
            duplicate = max(similarity(f["text"], t) for t, _ in old)
        elif memory is not None:
            duplicate = max(memory.similarity(f["text"], t, f.get("embedding"), e) for t, e in old)
        elif f.get("embedding") is not None and all(e is not None for _, e in old):
            duplicate = max(
                calibrated_repetition(cosine_similarity(f["embedding"], e))
                for _, e in old
            )
        elif similarity_mode == "semantic":
            raise ValueError(
                "semantic similarity_mode requires a SemanticMemory/encoder or precomputed fact embeddings"
            )
        else:
            duplicate = max(similarity(f["text"], t) for t, _ in old)
        terms.append(f["importance"] / 3 * (1 - coverage) * (1 - duplicate))
    return sum(terms) / len(terms) if terms else 0.0


def available_slot(event, seconds, gaps, occupied, duration, max_delay=3.0, max_lead=0.5):
    """Earliest feasible start nearest event, reserving the entire spoken interval."""
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    possible = []
    for gap in gaps:
        left, right = max(0, float(gap[0]), event - max_lead), min(duration, float(gap[1]))
        upper = min(right - seconds, event + max_delay)
        if left > upper + 1e-8:
            continue
        starts = {left, min(max(event, left), upper)}
        starts.update(end for _, end in occupied if left <= end <= upper)
        starts.update(start - seconds for start, _ in occupied if left <= start - seconds <= upper)
        for start in starts:
            if all(start + seconds <= a + 1e-8 or start >= b - 1e-8 for a, b in occupied):
                possible.append(start)
    return min(possible, key=lambda s: (abs(s - event), s)) if possible else None


def select(
    candidates,
    *,
    k,
    duration,
    gaps=None,
    mode="flat",
    audio_penalty=True,
    time_fraction=0.2,
    bin_seconds=60.0,
    qa=False,
    base_scores=False,
    memory=None,
    similarity_mode="auto",
    audio_mode="hybrid",
    audio_weight=1.0,
    raw_sim_low=0.20,
    raw_sim_high=0.45,
    silence_db=-50.0,
):
    """Greedy marginal utility, optionally with a half-budget temporal reserve.

    Hierarchical reserve uses largest remainder duration shares. Infeasible
    reserves return to the global pool. Stable IDs resolve ties deterministically.
    No forced fill when marginal utility is zero. A supplied base_score makes
    the shared scheduler usable with audio-only or teammate ranked candidates.
    """
    if mode not in ("flat", "hierarchical") or k < 0 or duration <= 0 or bin_seconds <= 0:
        raise ValueError("invalid selection settings")
    if not 0 < time_fraction <= 1:
        raise ValueError("time_fraction outside (0,1]")
    if similarity_mode not in SIMILARITY_MODES:
        raise ValueError(f"unknown similarity_mode {similarity_mode!r}; expected one of {SIMILARITY_MODES}")
    if audio_mode not in AUDIO_MODES:
        raise ValueError(f"unknown audio_mode {audio_mode!r}; expected one of {AUDIO_MODES}")
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate IDs")
    selected, occupied, used, decisions = [], [], set(), []
    budget = duration * time_fraction
    eligible = [c for c in candidates if not c.get("error") and 0 <= c["event_time"] <= duration]

    all_precomputed = bool(eligible) and all(
        f.get("embedding") is not None
        for c in eligible
        for f in c.get("facts", [])
    )
    if not base_scores and eligible and similarity_mode == "semantic":
        if memory is None and not all_precomputed:
            raise ValueError(
                "semantic similarity_mode requires a SemanticMemory/encoder or precomputed fact embeddings"
            )
    if not base_scores and memory is not None and similarity_mode != "lexical":
        texts_to_preload = [
            f["text"]
            for c in eligible
            for f in c.get("facts", [])
            if f.get("embedding") is None and isinstance(f.get("text"), str) and f["text"].strip()
        ]
        if texts_to_preload:
            memory.preload(texts_to_preload)

    if similarity_mode == "lexical":
        resolved_similarity_mode = "lexical"
    elif memory is not None or (all_precomputed and any(c.get("facts") for c in eligible)):
        resolved_similarity_mode = "semantic"
    else:
        resolved_similarity_mode = "lexical"

    def pick(bin_id=None):
        choices = []
        for c in eligible:
            if c["id"] in used or (bin_id is not None and int(c["event_time"] // bin_seconds) != bin_id):
                continue
            score = (
                float(c["base_score"])
                if base_scores
                else utility(
                    c,
                    selected,
                    audio_penalty,
                    memory=memory,
                    similarity_mode=similarity_mode,
                    audio_mode=audio_mode,
                    audio_weight=audio_weight,
                    raw_sim_low=raw_sim_low,
                    raw_sim_high=raw_sim_high,
                    silence_db=silence_db,
                )
            )
            if not math.isfinite(score) or score <= 1e-8:
                continue
            seconds = float(c.get("tts_duration_seconds", c.get("estimated_seconds", 5.0)))
            if qa:
                start = c["event_time"]
            else:
                if sum(b - a for a, b in occupied) + seconds > budget + 1e-8:
                    continue
                start = available_slot(c["event_time"], seconds, gaps or [], occupied, duration)
            if start is not None:
                choices.append((-score, c["id"], c, start, seconds))
        if not choices:
            return False
        neg, _, c, start, seconds = min(choices, key=lambda x: (x[0], x[1]))
        selected.append({**c, "time": start, "marginal_utility": -neg,
                         "scheduled_seconds": seconds, "delay_seconds": start - c["event_time"]})
        used.add(c["id"])
        if not qa:
            occupied.append((start, start + seconds))
        return True
    quotas = {}
    if mode == "hierarchical" and k:
        bins = sorted({int(c["event_time"] // bin_seconds) for c in eligible if c["event_time"] < duration})
        lengths = {b: min(bin_seconds, duration - b * bin_seconds) for b in bins}
        reserve = k // 2
        total = sum(lengths.values())
        shares = {b: reserve * lengths[b] / total for b in bins} if total else {}
        quotas = {b: math.floor(v) for b, v in shares.items()}
        for b in sorted(bins, key=lambda b: (-(shares[b] - quotas[b]), b))[:reserve - sum(quotas.values())]:
            quotas[b] += 1
        # Round-robin avoids consuming all scheduling capacity in the first bin.
        for r in range(max(quotas.values(), default=0)):
            for b in bins:
                if r < quotas[b]:
                    pick(b)
    while len(selected) < k and pick():
        pass
    for c in candidates:
        if c["id"] not in used:
            decisions.append({"id": c["id"], "reason": c.get("error") or "budget_feasibility_or_nonpositive_utility"})
    return {"selected": sorted(selected, key=lambda c: (c["time"], c["id"])),
            "rejected": decisions, "requested_k": k, "realized_k": len(selected),
            "narration_seconds": sum(b - a for a, b in occupied), "reserved_quotas": quotas,
            "qa": qa, "mode": mode, "time_budget_seconds": budget,
            "similarity_mode": resolved_similarity_mode, "audio_mode": audio_mode}
