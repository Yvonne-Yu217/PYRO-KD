"""Soundtrack-residual selectors: describe important visuals the soundtrack does not convey.

Audio description guidelines ask describers to prioritise essential visual
information and to skip what dialogue or sound already tells the listener. The
change-driven selectors (V, A_cue, AV, AV_v2) instead rank how much the frame
or the audio changed. This module scores *what* is on screen and *whether the
soundtrack already conveys it*, on a label-free 1-second candidate grid:

- I(t), visual importance: CLIP softmax mass of the frame on guideline-priority
  concepts (actions, entrances, settings, on-screen text, reactions) against
  low-information concepts (a person talking in close-up, dark frames).
- R(t), soundtrack explanation: the share of that high-priority mass whose
  paired sound (gun -> gunshot, phone -> ringtone, ...) the AST tagger detects
  near t.
- D(t), deictic dialogue: "look", "over there", ... (the dialogue points at a
  visual fact without stating it).
- N(t), audio-only need: (1 - speech share near t) x (1 - posterior of any
  identifiable sound source). It is what an audio-only selector can know: where
  the soundtrack tells the listener least.

Variants (all constants come from configs/soundtrack_residual.json):

- V_sr:  I(t)
- AV_sr: I(t) * (1 - R(t)) + w_d * D(t)
- A_sr:  w_n * N(t) + w_d * D(t)      (never reads visual inputs)

Every variant uses the same candidate grid, the shared gap snapping of the
two-stage selector, the same overlap and headroom penalties, t_min and
temporal MMR. V_sr and AV_sr add CLIP-similarity MMR (visual memory), which
A_sr cannot have. Allocation is flat (one global top-K) or hierarchical (fixed
time bins, one slot per non-empty bin by score mass, then largest remainder
by mass), with t_min and MMR memory carried across bins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.generation.prompts import word_limit_for_gap
from src.selection import two_stage
from src.selection.cues import CueBundle
from src.utils.audio_features import available_gap

VARIANTS = ("V_sr", "A_sr", "AV_sr")
VISUAL_VARIANTS = ("V_sr", "AV_sr")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "soundtrack_residual.json"


def load_config(path: str | Path | None = None) -> dict:
    cfg = json.loads(Path(path or DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    groups = {c["group"] for c in cfg["concepts"]}
    if not groups <= {"high", "low"} or "high" not in groups:
        raise ValueError("concept groups must be 'high'/'low' with at least one 'high'")
    ids = [c["id"] for c in cfg["concepts"]]
    if len(set(ids)) != len(ids):
        raise ValueError("concept ids must be unique")
    return cfg


def config_identity(cfg: dict) -> str:
    """Hash of the whole soundtrack-residual config (concepts, constants, allocation)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def concept_prompts(cfg: dict) -> list[str]:
    return [cfg["prompt_template"].format(c["prompt"]) for c in cfg["concepts"]]


def bank_identity(cfg: dict) -> str:
    """Hash of what determines the text embeddings: model, weights and prompts."""
    ident = {"model": cfg["clip_model"], "pretrained": cfg["clip_pretrained"], "prompts": concept_prompts(cfg)}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]


def load_bank(path: str | Path, cfg: dict):
    """(concepts x dims) unit text embeddings, checked against the concept config."""
    import numpy as np

    data = np.load(path, allow_pickle=False)
    identity = str(data["identity"])
    if identity != bank_identity(cfg):
        raise ValueError(f"concept bank {path} was built for identity {identity}, config needs {bank_identity(cfg)}; "
                         "rebuild it with scripts/build_sr_concept_bank.py")
    emb = np.asarray(data["embeddings"], dtype=np.float32)
    if emb.shape[0] != len(cfg["concepts"]):
        raise ValueError("concept bank rows do not match the concept list")
    return emb


# ---------------------------------------------------------------- score terms

def concept_probabilities(frame_embeddings, bank, logit_scale: float):
    """softmax(logit_scale * cos) over concepts for each frame: (frames x concepts)."""
    import numpy as np

    logits = logit_scale * (np.asarray(frame_embeddings, dtype=np.float32) @ bank.T)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def _window_max(times: list[float], values: list[float], t: float, half: float) -> float:
    best = 0.0
    for x, v in zip(times, values):
        if abs(x - t) <= half + 1e-9 and v > best:
            best = v
    return best


@dataclass
class AudioTracks:
    """Per-label tagger posteriors (only labels the concept bank or need term uses)."""

    times: list[float]
    by_label: dict[str, list[float]]

    def max_near(self, labels: list[str], t: float, half: float) -> float:
        return max((_window_max(self.times, self.by_label[l], t, half) for l in labels if l in self.by_label),
                   default=0.0)


def audio_tracks(audio_cues: dict | None, labels: set[str]) -> AudioTracks | None:
    tagger = (audio_cues or {}).get("tagger")
    if not tagger:
        return None
    names = list(tagger["labels"])
    cols = {name: i for i, name in enumerate(names) if name in labels}
    rows = tagger["posteriors"]
    return AudioTracks([float(t) for t in tagger["times"]],
                       {name: [float(r[i]) for r in rows] for name, i in cols.items()})


def speech_share(speech: list[tuple[float, float]] | None, t: float, half: float) -> float:
    if not speech:
        return 0.0
    lo, hi = t - half, t + half
    covered = sum(max(0.0, min(hi, e) - max(lo, s)) for s, e in speech)
    return min(1.0, covered / (hi - lo))


@dataclass
class Terms:
    importance: float = 0.0
    explained: float = 0.0
    deictic: float = 0.0
    need: float = 0.0
    top_concept: str | None = None
    top_sound: str | None = None


def score_terms(variant: str, t: float, bundle: CueBundle, cfg: dict, probs_at, tracks: AudioTracks | None) -> Terms:
    """The per-candidate terms; probs_at(t) gives the frame's concept probabilities (visual variants)."""
    concepts = cfg["concepts"]
    acfg, scfg = cfg["audio"], cfg["scores"]
    half = float(acfg["window_seconds"])
    sat = float(acfg["posterior_saturation"])
    out = Terms()
    if bundle.sc.get("deictic"):
        out.deictic = bundle.window_max(bundle.sc["deictic"], t, half)
    if variant in VISUAL_VARIANTS:
        p = probs_at(t)
        high = [i for i, c in enumerate(concepts) if c["group"] == "high"]
        mass = float(sum(p[i] for i in high))
        out.importance = mass
        out.top_concept = concepts[max(range(len(concepts)), key=lambda i: p[i])]["id"]
        if variant == "AV_sr" and tracks is not None and mass > 0:
            explained, best = 0.0, (0.0, None)
            for i in high:
                sounds = concepts[i]["sounds"]
                if not sounds:
                    continue
                a = min(1.0, tracks.max_near(sounds, t, half) / sat)
                explained += float(p[i]) * a
                if float(p[i]) * a > best[0]:
                    best = (float(p[i]) * a, concepts[i]["id"])
            out.explained = explained / mass
            out.top_sound = best[1]
    if variant == "A_sr":
        identifiable = sorted({s for c in concepts for s in c["sounds"]} - set(acfg.get("identifiable_exclude", [])))
        ident = min(1.0, tracks.max_near(identifiable, t, half) / sat) if tracks is not None else 0.0
        share = speech_share(bundle.speech, t, float(scfg["speech_window_seconds"]))
        out.need = (1.0 - share) * (1.0 - ident)
    return out


def info_score(variant: str, terms: Terms, cfg: dict) -> float:
    w_d = float(cfg["scores"]["deictic_weight"])
    if variant == "V_sr":
        return terms.importance
    if variant == "AV_sr":
        return terms.importance * (1.0 - terms.explained) + w_d * terms.deictic
    if variant == "A_sr":
        return float(cfg["scores"]["need_weight"]) * terms.need + w_d * terms.deictic
    raise ValueError(f"unknown soundtrack-residual variant {variant!r}; known: {VARIANTS}")


# ------------------------------------------------------------ candidates

@dataclass
class SRResult:
    times: list[float]
    selected: list[dict]
    status: str = "ok"
    diagnostics: dict = field(default_factory=dict)


def _two_stage_cfg(variant: str, cfg: dict) -> dict:
    """Options for two_stage.greedy_select: the salience weights are zero, so only c.score,
    t_min and the MMR terms act."""
    sel = cfg["selection"]
    return two_stage.merge_config({
        "weights": {"vn": 0.0, "nse": 0.0, "sc": 0.0, "av_disagreement": 0.0, "gf": 0.0, "op": 0.0},
        "novelty_mode": "local",
        "diversity": "mmr",
        "mmr_lambda": float(sel["mmr_lambda"]),
        "mmr_temporal_lambda": float(sel["mmr_temporal_lambda"]),
    })


def generate(variant: str, bundle: CueBundle, cfg: dict, bank=None, audio_cues: dict | None = None):
    """Scored, gap-snapped candidates (one per placement, best score kept) and diagnostics."""
    import numpy as np

    if variant not in VARIANTS:
        raise ValueError(f"unknown soundtrack-residual variant {variant!r}; known: {VARIANTS}")
    sel = cfg["selection"]
    diagnostics: dict[str, Any] = {"variant": variant, "dropped_infeasible": 0, "streams_missing": dict(bundle.missing)}
    if bundle.gaps is None:
        diagnostics["status"] = "no_vad"
        return [], diagnostics
    visual = variant in VISUAL_VARIANTS
    probs = None
    if visual:
        if bundle.embeddings is None or not bundle.frame_times or bank is None:
            diagnostics["status"] = "no_visual"
            return [], diagnostics
        probs = concept_probabilities(bundle.embeddings, bank, float(cfg["logit_scale"]))

    def probs_at(t: float):
        import bisect

        i = bisect.bisect_left(bundle.frame_times, t)
        near = [j for j in (i - 1, i) if 0 <= j < len(bundle.frame_times)]
        return probs[min(near, key=lambda j: abs(bundle.frame_times[j] - t))]

    labels = {s for c in cfg["concepts"] for s in c["sounds"]}
    tracks = audio_tracks(audio_cues, labels)
    if tracks is None and variant in ("AV_sr", "A_sr"):
        diagnostics["streams_missing"].setdefault("tagger_posteriors", "no tagger posteriors in audio_cues")

    intervals = two_stage.feasible_intervals(bundle, int(sel["min_words"]))
    render_seconds = int(sel["min_words"]) / (2.5 * 1.2)
    step = float(sel["grid_seconds"])
    n = int(math.floor(bundle.duration / step)) + 1
    best: dict[float, two_stage.Candidate] = {}
    for k in range(n):
        t = round(k * step, 3)
        if t > bundle.duration:
            break
        p = two_stage.snap(t, intervals, float(sel["max_lag_seconds"]), float(sel["max_lead_seconds"]))
        if p is None:
            diagnostics["dropped_infeasible"] += 1
            continue
        p = round(p, 3)
        terms = score_terms(variant, t, bundle, cfg, probs_at, tracks)
        info = info_score(variant, terms, cfg)
        words = word_limit_for_gap(available_gap(p, bundle.speech or [], bundle.duration))
        op = two_stage.overlap_fraction(p, bundle.speech, render_seconds)
        shortfall = max(0, int(sel["headroom_min_words"]) - words)
        c = two_stage.Candidate(event_time=t, source="grid", time=p)
        c.salience = info
        c.op = op
        c.score = info - float(sel["op_weight"]) * op - float(sel["headroom_penalty"]) * shortfall
        c.components = {"sr": {"importance": round(terms.importance, 4), "explained": round(terms.explained, 4),
                               "deictic": round(terms.deictic, 4), "need": round(terms.need, 4),
                               "top_concept": terms.top_concept, "top_sound": terms.top_sound,
                               "words": words}}
        prev = best.get(p)
        if prev is None or c.score > prev.score:
            best[p] = c
    candidates = sorted(best.values(), key=lambda c: c.time)
    diagnostics["n_candidates"] = len(candidates)
    return candidates, diagnostics


# -------------------------------------------------------------- allocation

def bins(duration: float, width: float) -> list[tuple[float, float]]:
    if width <= 0:
        raise ValueError("bin_seconds must be positive")
    n = max(1, int(math.ceil(duration / width - 1e-9)))
    return [(i * width, min(duration, (i + 1) * width)) for i in range(n)]


def allocate(masses: list[float], capacities: list[int], k: int) -> list[int]:
    """Slots per bin: one per bin with capacity, by mass (ties: earlier bin), while slots remain;
    the rest by largest remainder in proportion to mass, capped by capacity, leftovers passed on."""
    n = len(masses)
    quota = [0] * n
    remaining = min(k, sum(capacities))
    order = sorted((i for i in range(n) if capacities[i] > 0), key=lambda i: (-masses[i], i))
    for i in order:
        if remaining == 0:
            break
        quota[i] += 1
        remaining -= 1
    while remaining > 0:
        open_bins = [i for i in range(n) if quota[i] < capacities[i]]
        if not open_bins:
            break
        total = sum(max(0.0, masses[i]) for i in open_bins)
        weights = {i: (max(0.0, masses[i]) / total if total > 0 else 1.0 / len(open_bins)) for i in open_bins}
        share = {i: remaining * weights[i] for i in open_bins}
        given = 0
        for i in open_bins:
            add = min(capacities[i] - quota[i], int(math.floor(share[i])))
            quota[i] += add
            given += add
        remaining -= given
        if remaining > 0:
            rest = sorted((i for i in open_bins if quota[i] < capacities[i]),
                          key=lambda i: (-(share[i] - math.floor(share[i])), -masses[i], i))
            for i in rest[:remaining]:
                quota[i] += 1
            remaining -= min(remaining, len(rest))
    return quota


def _capacity(times: list[float], t_min: float) -> int:
    count, last = 0, -math.inf
    for t in sorted(times):
        if t - last >= t_min - 1e-9:
            count += 1
            last = t
    return count


def select(variant: str, bundle: CueBundle, k: int, cfg: dict, bank=None, audio_cues: dict | None = None,
           budget: str = "flat") -> SRResult:
    candidates, diagnostics = generate(variant, bundle, cfg, bank, audio_cues)
    status = diagnostics.pop("status", None)
    if status == "no_vad":
        return SRResult([], [], "missing_vad", diagnostics)
    if status == "no_visual":
        return SRResult([], [], "missing_visual_features", diagnostics)
    gcfg = _two_stage_cfg(variant, cfg)
    if variant not in VISUAL_VARIANTS:
        bundle = _without_visual(bundle)
    diagnostics["budget"] = budget
    if budget == "flat":
        chosen = two_stage.greedy_select(candidates, k, bundle, gcfg)
    elif budget == "hierarchical":
        chosen = _select_hierarchical(candidates, k, bundle, gcfg, cfg, diagnostics)
    else:
        raise ValueError("budget must be 'flat' or 'hierarchical'")
    diagnostics["shortfall"] = k - len(chosen)
    return SRResult([c.time for c in chosen], [c.to_dict() for c in chosen], "ok", diagnostics)


def _without_visual(bundle: CueBundle) -> CueBundle:
    """A_sr must not use CLIP similarity for MMR even if the bundle carries embeddings."""
    if bundle.embeddings is None:
        return bundle
    import copy

    clone = copy.copy(bundle)
    clone.embeddings = None
    return clone


def _select_hierarchical(candidates, k, bundle, gcfg, cfg, diagnostics):
    hcfg = cfg["hierarchy"]
    edges = bins(bundle.duration, float(hcfg["bin_seconds"]))
    t_min = gcfg["min_separation"]
    members = [[c for c in candidates if lo <= c.time < hi or (i == len(edges) - 1 and c.time == hi)]
               for i, (lo, hi) in enumerate(edges)]
    top = int(hcfg["mass_top"])
    masses = [sum(sorted((max(0.0, c.score) for c in m), reverse=True)[:top]) for m in members]
    capacities = [_capacity([c.time for c in m], t_min) for m in members]
    quota = allocate(masses, capacities, k)
    state = two_stage.SelectionState()
    chosen: list = []
    carry = 0
    for (lo, hi), m, q in zip(edges, members, quota):
        want = q + carry
        picks = two_stage.greedy_select(m, want, bundle, gcfg, state, (lo, hi)) if want > 0 else []
        carry = want - len(picks)
        for c in picks:
            state.times.append(c.time)
            if bundle.embeddings is not None:
                state.memory.append(bundle.embedding_near(c.time))
        chosen.extend(picks)
    diagnostics["bins"] = [{"start": lo, "end": hi, "mass": round(ms, 4), "capacity": cap, "quota": q,
                            "picked": sum(1 for c in chosen if lo <= c.time < hi or (i == len(edges) - 1 and c.time == hi))}
                           for i, ((lo, hi), ms, cap, q) in enumerate(zip(edges, masses, capacities, quota))]
    if carry > 0:
        # Unused slots from the last bins: offer them globally under the same memory.
        rest = [c for c in candidates if c not in chosen]
        extra = two_stage.greedy_select(rest, carry, bundle, gcfg, state)
        chosen.extend(extra)
        diagnostics["carried_to_global"] = len(extra)
    return sorted(chosen, key=lambda c: c.time)
