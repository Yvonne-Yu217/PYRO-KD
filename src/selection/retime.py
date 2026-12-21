"""Timing inside a pause: move already-selected moments without changing which pauses were chosen.

Used by the AV timing sweep (docs/results/av-timing-vlm/MATRIX.md, timings T11-T42). Selection picks a
time p; if p lies in a usable VAD gap (s, e), retiming moves it to a new start inside [s, e - need],
where need = min_words / 3 s keeps room for the minimum narration. Moments outside any gap, and
moves that would break the minimum separation from another pick, keep their original time.

Modes (``retime`` option of the two-stage selector; ``None`` = off):
  {"mode": "delay", "seconds": d}             s + d
  {"mode": "fraction", "value": f}            s + f * (e - s)
  {"mode": "visual", "window": W}             strongest visual moment in [s, s + W] (W = null: whole
                                              pause): a shot cut if any (highest visual novelty among
                                              cuts), else the visual-novelty peak; fallback s + 2 s
  {"mode": "delay_visual", "seconds": d}      strongest visual moment in [s + d, e - need]; fallback s + d
"""

from __future__ import annotations

from typing import Sequence

WORDS_PER_SECOND = 3.0
MODES = ("delay", "fraction", "visual", "delay_visual")


def validate(spec: dict | None) -> None:
    if spec is None:
        return
    if not isinstance(spec, dict) or spec.get("mode") not in MODES:
        raise ValueError(f"retime mode must be one of {MODES}")
    if spec["mode"] in ("delay", "delay_visual") and float(spec.get("seconds", -1)) < 0:
        raise ValueError("retime seconds must be >= 0")
    if spec["mode"] == "fraction" and not 0.0 <= float(spec.get("value", -1)) <= 1.0:
        raise ValueError("retime fraction must be in [0, 1]")
    if spec["mode"] == "visual" and spec.get("window") is not None and float(spec["window"]) <= 0:
        raise ValueError("retime window must be positive or null")


def needs_visual(spec: dict | None) -> bool:
    return bool(spec) and spec["mode"] in ("visual", "delay_visual")


def containing_gap(t: float, gaps: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    for s, e in gaps:
        if s - 1e-6 <= t <= e + 1e-6:
            return (s, e)
    return None


def strongest_visual(lo: float, hi: float, grid: Sequence[float] | None, vn: Sequence[float] | None,
                     shots: Sequence[float] | None) -> float | None:
    """Shot cut in [lo, hi] with the highest visual novelty, else the visual-novelty peak there."""
    if hi < lo:
        return None

    def vn_at(t: float) -> float:
        if not grid or vn is None:
            return 0.0
        hop = grid[1] - grid[0] if len(grid) > 1 else 1.0
        i = min(len(grid) - 1, max(0, int(round(t / hop))))
        return vn[i]

    cuts = [c for c in (shots or []) if lo <= c <= hi]
    if cuts:
        return max(cuts, key=lambda c: (vn_at(c), -c))
    if not grid or vn is None:
        return None
    inside = [(t, v) for t, v in zip(grid, vn) if lo <= t <= hi]
    if not inside:
        return None
    return max(inside, key=lambda tv: (tv[1], -tv[0]))[0]


def target_time(p: float, gap: tuple[float, float], spec: dict, min_words: int,
                grid=None, vn=None, shots=None) -> float | None:
    s, e = gap
    latest = e - min_words / WORDS_PER_SECOND
    if latest < s:
        return None
    mode = spec["mode"]
    if mode == "delay":
        t = s + float(spec["seconds"])
    elif mode == "fraction":
        t = s + float(spec["value"]) * (e - s)
    elif mode == "visual":
        w = spec.get("window")
        hi = latest if w is None else min(latest, s + float(w))
        t = strongest_visual(s, hi, grid, vn, shots)
        if t is None:
            t = s + 2.0
    else:  # delay_visual
        d = float(spec["seconds"])
        t = strongest_visual(min(s + d, latest), latest, grid, vn, shots)
        if t is None:
            t = s + d
    return round(min(max(t, s), latest), 3)


def retime(times: Sequence[float], gaps: Sequence[tuple[float, float]] | None, spec: dict | None,
           min_words: int, min_separation: float, grid=None, vn=None, shots=None) -> tuple[list[float], dict]:
    """New times (same order as the input), plus counts of moved / kept moments."""
    stats = {"moved": 0, "outside_gap": 0, "kept_for_separation": 0, "no_room": 0}
    if not spec or not gaps:
        return list(times), stats
    out = list(times)
    order = sorted(range(len(out)), key=lambda i: out[i])
    for i in order:
        gap = containing_gap(out[i], gaps)
        if gap is None:
            stats["outside_gap"] += 1
            continue
        t = target_time(out[i], gap, spec, min_words, grid, vn, shots)
        if t is None:
            stats["no_room"] += 1
            continue
        if any(j != i and abs(t - out[j]) < min_separation - 1e-9 for j in range(len(out))):
            stats["kept_for_separation"] += 1
            continue
        if t != out[i]:
            stats["moved"] += 1
        out[i] = t
    return out, stats
