"""One interface over every selector and ablation variant.

A selector spec is {"name": str, "kind": one of KINDS, "options": {...},
"budget": "flat" | "hierarchical", "hierarchy": {...}}. `name` is the label in
outputs; `kind` picks the implementation:

- U: uniform t_i = i * D / (K + 1) (src/utils/selection.py)
- O: oracle, human AD starts capped at K (upper bound; never deployable)
- A: the team's gap-quality audio selector (src/utils/audio_selector.py),
     unchanged; needs VAD features
- V: the team's CLIP-novelty + shot selector (src/utils/visual_features.py),
     unchanged; needs visual features
- two_stage: the proposal's fused selector (src/selection/two_stage.py); AV,
     A_cue and V_mem are presets of it (see PRESETS)
- soundtrack_residual: V_sr / A_sr / AV_sr (src/selection/soundtrack_residual.py),
     which rank visual importance not conveyed by the soundtrack; options:
     {"variant", "concept_bank": path to the .npz text bank, "config": optional path}

Every selector receives the same K and returns times in seconds; nothing here
generates text, so selector-only runs never touch an MLLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from src.selection import retime as retime_mod, soundtrack_residual, two_stage
from src.selection.cues import CueBundle, build_cue_bundle
from src.selection.hierarchical import select_hierarchical
from src.utils.audio_selector import AudioSelector
from src.utils.selection import oracle_timestamps, uniform_timestamps

KINDS = ("U", "O", "A", "V", "two_stage", "soundtrack_residual")

# Presets of the two-stage selector. Weights are untuned placeholders.
PRESETS: dict[str, dict[str, Any]] = {
    # AV: the full fused score with running novelty memory (frozen Revision 1.5 preset).
    "AV": {"novelty_mode": "memory"},
    # AV_v2: test-informed revision addressing visual dominance, temporal clustering,
    # fill inflation, and tight-gap word-budget overruns.
    "AV_v2": {
        "weights": {"vn": 0.5, "nse": 0.5, "sc": 0.5, "av_disagreement": 0.0, "gf": 0.5, "op": 1.0},
        "novelty_mode": "memory",
        "memory_blend": 0.25,
        "memory_ignore_fill_boost": True,
        "mmr_temporal_lambda": 0.25,
        "headroom_min_words": 6,
        "headroom_penalty": 0.05,
    },
    # A as the proposal defines it (speech cues + NSE, snapped to VAD gaps, no
    # visual input). Coexists with the team's A; see DEVELOPMENT_LOG.
    "A_cue": {
        "weights": {"vn": 0.0, "av_disagreement": 0.0},
        "candidate_streams": ["nse", "sc"],
        "diversity": "mmr",
    },
    # V with running-memory novelty (ablation 8), placed at the event time like V.
    "V_mem": {
        "weights": {"nse": 0.0, "sc": 0.0, "av_disagreement": 0.0, "gf": 0.0, "op": 0.0},
        "candidate_streams": ["vn"],
        "novelty_mode": "memory",
        "placement": "event",
        "require_vad": False,
    },
}

DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "U": {"name": "U", "kind": "U"},
    "O": {"name": "O", "kind": "O"},
    "A": {"name": "A", "kind": "A"},
    "V": {"name": "V", "kind": "V"},
    "AV": {"name": "AV", "kind": "two_stage", "options": PRESETS["AV"]},
    "AV_v2": {"name": "AV_v2", "kind": "two_stage", "options": PRESETS["AV_v2"]},
    "A_cue": {"name": "A_cue", "kind": "two_stage", "options": PRESETS["A_cue"]},
    "V_mem": {"name": "V_mem", "kind": "two_stage", "options": PRESETS["V_mem"]},
    **{v: {"name": v, "kind": "soundtrack_residual", "options": {"variant": v}} for v in soundtrack_residual.VARIANTS},
}


@dataclass
class SelectionContext:
    """Validated inputs for one video; any field may be None when unavailable."""

    video_id: str
    duration: float
    audio_features: dict | None = None
    audio_cues: dict | None = None
    visual_features: dict | None = None
    embeddings: Any = None
    ground_truth: list[float] | None = None  # O only
    missing: dict[str, str] = field(default_factory=dict)
    bundle_config: dict | None = None
    _bundles: dict = field(default_factory=dict)

    def bundle(self, use_visual: bool = True) -> CueBundle:
        """The cue bundle; use_visual=False builds it from audio inputs only, so a selector that is
        defined as audio-only cannot pick up CLIP novelty, shots or embeddings from a visual cache."""
        if use_visual not in self._bundles:
            self._bundles[use_visual] = build_cue_bundle(
                self.duration, self.audio_features, self.audio_cues,
                self.visual_features if use_visual else None, self.embeddings if use_visual else None,
                self.bundle_config, self.missing,
            )
        return self._bundles[use_visual]


@dataclass
class Selection:
    selector: str
    times: list[float]
    status: str
    k: int
    details: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    @property
    def shortfall(self) -> int:
        return self.k - len(self.times)


def resolve_spec(spec: str | dict) -> dict:
    """A spec dict from a name (DEFAULT_SPECS) or a dict, with options merged onto its preset."""
    if isinstance(spec, str):
        if spec not in DEFAULT_SPECS:
            raise KeyError(f"unknown selector {spec!r}; known: {sorted(DEFAULT_SPECS)}")
        return json.loads(json.dumps(DEFAULT_SPECS[spec]))
    spec = json.loads(json.dumps(spec))
    base = DEFAULT_SPECS.get(spec.get("base", ""), {})
    merged = {**base, **{k: v for k, v in spec.items() if k != "base"}}
    if "base" in spec and base.get("kind") in ("two_stage", "soundtrack_residual"):
        options = json.loads(json.dumps(base.get("options", {})))
        for key, value in spec.get("options", {}).items():
            if isinstance(value, dict) and isinstance(options.get(key), dict):
                options[key].update(value)
            else:
                options[key] = value
        merged["options"] = options
    if merged.get("kind") not in KINDS:
        raise ValueError(f"selector kind must be one of {KINDS}; got {merged.get('kind')!r}")
    merged.setdefault("name", merged["kind"])
    if merged["kind"] == "two_stage":
        two_stage.merge_config(merged.get("options"))  # validate early
    if merged["kind"] == "soundtrack_residual":
        options = merged.get("options", {})
        if options.get("variant") not in soundtrack_residual.VARIANTS:
            raise ValueError(f"soundtrack_residual needs options.variant in {soundtrack_residual.VARIANTS}")
        if merged.get("budget", "flat") not in ("flat", "hierarchical"):
            raise ValueError("budget must be 'flat' or 'hierarchical'")
    return merged


def spec_uses_visual(spec: str | dict) -> bool:
    """True if the selector reads visual features: V, or a two-stage spec with a visual score term."""
    spec = resolve_spec(spec)
    if spec["kind"] == "V":
        return True
    if spec["kind"] == "soundtrack_residual":
        return spec["options"]["variant"] in soundtrack_residual.VISUAL_VARIANTS
    if spec["kind"] != "two_stage":
        return False
    cfg = two_stage.merge_config(spec.get("options"))
    weights = cfg["weights"]
    return (weights.get("vn", 0) != 0 or weights.get("av_disagreement", 0) != 0
            or float(cfg.get("pause_visual_weight", 0)) > 0
            or (cfg.get("retime") is not None and retime_mod.needs_visual(cfg["retime"])))


def run_selector(spec: str | dict, context: SelectionContext, k: int) -> Selection:
    """Select up to K moments for one video. Missing inputs give an explicit status."""
    spec = resolve_spec(spec)
    name, kind = spec["name"], spec["kind"]
    if kind == "U":
        return Selection(name, uniform_timestamps(context.duration, k), "ok", k)
    if kind == "O":
        if context.ground_truth is None:
            return Selection(name, [], "missing_ground_truth", k)
        return Selection(name, oracle_timestamps(context.ground_truth, k), "ok", k)
    if kind == "A":
        if context.audio_features is None:
            return Selection(name, [], "missing_audio_features", k,
                             diagnostics={"reason": context.missing.get("vad")})
        picks = AudioSelector(**spec.get("options", {})).select(context.audio_features, k)
        return Selection(name, [c.time for c in picks], "ok", k,
                         [{"time": c.time, "gap_start": c.gap_start, "gap_end": c.gap_end, "score": c.score} for c in picks])
    if kind == "V":
        if context.visual_features is None:
            return Selection(name, [], "missing_visual_features", k,
                             diagnostics={"reason": context.missing.get("visual")})
        from src.utils.visual_features import VisualCueSelector

        picks = VisualCueSelector(**spec.get("options", {})).select(context.visual_features, k)
        return Selection(name, [c.time for c in picks], "ok", k,
                         [{"time": c.time, "score": c.score, "novelty": c.novelty, "shot_boundary": c.shot_boundary} for c in picks])
    if kind == "soundtrack_residual":
        return _run_soundtrack_residual(spec, context, k)
    options = spec.get("options", {})
    cfg = two_stage.merge_config(options)
    uses_visual = spec_uses_visual(spec)
    if uses_visual and context.visual_features is None:
        return Selection(name, [], "missing_visual_features", k, diagnostics={"reason": context.missing.get("visual")})
    bundle = context.bundle(use_visual=uses_visual)
    # Sweep options that read vision without changing the selector's own streams (A_cue keeps its
    # audio-only candidates and diversity): a separate visual bundle, used only for those options.
    visual = None
    if (retime_mod.needs_visual(cfg["retime"]) or float(cfg["pause_visual_weight"]) > 0) \
            and context.visual_features is not None:
        visual = bundle if uses_visual else context.bundle(use_visual=True)
    if spec.get("budget", "flat") == "hierarchical":
        result = select_hierarchical(bundle, k, options, spec.get("hierarchy"), visual=visual)
    else:
        result = two_stage.select(bundle, k, options, visual=visual)
    status = result.status
    if status == "ok" and context.audio_cues is None and (
        cfg["weights"].get("nse", 0) != 0 or cfg["candidate_streams"] != ["vn"]
    ):
        status = "ok_degraded"  # ran without the NSE/SC streams; see diagnostics
    return Selection(name, result.times, status, k, result.selected, result.diagnostics)


def _run_soundtrack_residual(spec: dict, context: SelectionContext, k: int) -> Selection:
    options = spec.get("options", {})
    variant = options["variant"]
    cfg = soundtrack_residual.load_config(options.get("config"))
    identity = soundtrack_residual.config_identity(cfg)
    if options.get("config_identity") != identity:
        # The identity is part of the spec, so it is part of the run id: editing the concept bank or
        # any constant then gives a new run instead of silently reusing selections made with the old one.
        raise ValueError(f"{spec['name']}: options.config_identity must be {identity!r} for the current "
                         f"soundtrack-residual config (got {options.get('config_identity')!r})")
    visual = variant in soundtrack_residual.VISUAL_VARIANTS
    if visual and context.visual_features is None:
        return Selection(spec["name"], [], "missing_visual_features", k, diagnostics={"reason": context.missing.get("visual")})
    bank = None
    if visual:
        if not options.get("concept_bank"):
            raise ValueError(f"{spec['name']}: options.concept_bank (built by scripts/build_sr_concept_bank.py) is required")
        bank = soundtrack_residual.load_bank(options["concept_bank"], cfg)
    bundle = context.bundle(use_visual=visual)
    result = soundtrack_residual.select(variant, bundle, k, cfg, bank, context.audio_cues, spec.get("budget", "flat"))
    result.diagnostics["concept_bank_identity"] = soundtrack_residual.bank_identity(cfg)
    result.diagnostics["config_identity"] = identity
    status = result.status
    if status == "ok" and visual is False and context.audio_cues is None:
        status = "ok_degraded"
    if status == "ok" and variant == "AV_sr" and context.audio_cues is None:
        status = "ok_degraded"
    return Selection(spec["name"], result.times, status, k, result.selected, result.diagnostics)
