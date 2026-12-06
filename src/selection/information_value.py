"""Label-free fact utility and common AD scheduling. No dataset references enter here.

Scores are model proxies, not probabilities. V and AV differ only in the explicit
audio-coverage penalty. QA bypasses the speech scheduler entirely.
"""
from __future__ import annotations

import math
import re

COVERAGE = {"none": 0.0, "partial": 0.5, "full": 1.0, "unknown": 0.0}
STOP = set("a an the is are of in on to and with his her their this that it he she they".split())


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower())) - STOP


def similarity(a, b):
    x, y = tokens(a), tokens(b)
    return len(x & y) / len(x | y) if x and y else 0.0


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


def utility(candidate, selected, audio_penalty=True):
    """Discount repeated fact wording using global selected-event memory."""
    old = [f["text"] for row in selected for f in row.get("facts", [])]
    terms = []
    for f in candidate.get("facts", []):
        coverage = COVERAGE[f.get("coverage", "unknown")] if audio_penalty else 0
        duplicate = max((similarity(f["text"], t) for t in old), default=0)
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


def select(candidates, *, k, duration, gaps=None, mode="flat", audio_penalty=True,
           time_fraction=0.2, bin_seconds=60.0, qa=False, base_scores=False,
           cache_novelty=False, coverage_first=False, objective=None):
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
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate IDs")
    if objective is not None and (base_scores or cache_novelty):
        raise ValueError("custom objective cannot be combined with another score")
    selected, occupied, used, decisions = [], [], set(), []
    budget = duration * time_fraction
    eligible = [c for c in candidates if not c.get("error") and 0 <= c["event_time"] <= duration]
    # Equivalent maximum-over-selected memory; retain the reference path for audits.
    fact_tokens = {c['id']: [tokens(f['text']) for f in c.get('facts', [])]
                   for c in eligible} if cache_novelty and not base_scores else {}
    redundancy = {ident: [0.0] * len(fs) for ident, fs in fact_tokens.items()}

    def cached_score(c):
        terms = []
        for f, duplicate in zip(c.get('facts', []), redundancy[c['id']]):
            coverage = COVERAGE[f.get('coverage', 'unknown')] if audio_penalty else 0
            terms.append(f['importance'] / 3 * (1 - coverage) * (1 - duplicate))
        return sum(terms) / len(terms) if terms else 0.0

    def remember(chosen):
        for ident, fs in fact_tokens.items():
            if ident in used:
                continue
            for i, x in enumerate(fs):
                for y in fact_tokens[chosen['id']]:
                    score = len(x & y) / len(x | y) if x and y else 0.0
                    redundancy[ident][i] = max(redundancy[ident][i], score)

    def pick(bin_id=None):
        choices = []
        for c in eligible:
            if c["id"] in used or (bin_id is not None and int(c["event_time"] // bin_seconds) != bin_id):
                continue
            score = (objective.score(c) if objective is not None else
                     float(c["base_score"]) if base_scores else cached_score(c)
                     if cache_novelty else utility(c, selected, audio_penalty))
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
        if objective is not None:
            objective.remember(c)
        if cache_novelty and not base_scores:
            remember(c)
        if not qa:
            occupied.append((start, start + seconds))
        return True
    quotas = {}
    if mode == "hierarchical" and k:
        bins = sorted({int(c["event_time"] // bin_seconds) for c in eligible if c["event_time"] < duration})
        lengths = {b: min(bin_seconds, duration - b * bin_seconds) for b in bins}
        if coverage_first:
            # Spread scarce reservations over the full sequence, never a prefix.
            reserve = min(k, len(bins))
            indices = {math.floor((j + 0.5) * len(bins) / reserve)
                       for j in range(reserve)}
            quotas = {b: int(i in indices) for i, b in enumerate(bins)}
        else:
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
            "qa": qa, "mode": mode, "time_budget_seconds": budget}
