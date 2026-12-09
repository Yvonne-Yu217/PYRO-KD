"""Stage A of the AV timing x VLM sweep: selector-only F1 per clip for every selector x timing variant.

Variants (docs/results/av-timing-vlm/MATRIX.md):
  selectors  A_cue, AV_v2, AV_pf(lambda) where AV_pf = A_cue + lambda * peak visual novelty of the pause
  timings    T00 current; T01-T09 snap lag/lead grid; T11-T15 delay; T21-T24 fraction;
             T31-T33 visual window; T41-T42 delay then visual
Writes one JSON with per-video F1 / precision / recall / picks for each variant, plus run metadata.
Refuses test memberships: dataset.subset must be "dev" (the tuning sets).

    python scripts/sweep_timing.py --config configs/experiments/sweep_tune_rf_val.toml --output out.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import temporal_precision_recall_f1  # noqa: E402
from src.experiments.config import ConfigError, get, load_config  # noqa: E402
from src.experiments.data import k_for, load_context, load_records  # noqa: E402
from src.selection.registry import resolve_spec, run_selector  # noqa: E402


def timings() -> dict[str, dict]:
    """Timing code -> option overrides for the two-stage selector."""
    out: dict[str, dict] = {"T00": {}}
    n = 1
    for lag in (1.5, 3.0, 6.0):
        for lead in (0.0, 0.5, 1.5):
            out[f"T0{n}"] = {"max_lag_seconds": lag, "max_lead_seconds": lead}
            n += 1
    for i, d in enumerate((1, 2, 3, 4, 6), 1):
        out[f"T1{i}"] = {"retime": {"mode": "delay", "seconds": d}}
    for i, f in enumerate((0.1, 0.2, 0.3, 0.5), 1):
        out[f"T2{i}"] = {"retime": {"mode": "fraction", "value": f}}
    for i, w in enumerate((4, 8, None), 1):
        out[f"T3{i}"] = {"retime": {"mode": "visual", "window": w}}
    for i, d in enumerate((1, 2), 1):
        out[f"T4{i}"] = {"retime": {"mode": "delay_visual", "seconds": d}}
    del out["T05"]  # lag 3.0 / lead 0.5 is T00
    return out


def selectors(cfg: dict, lambdas: tuple[float, ...]) -> dict[str, dict]:
    """Base specs, taking A_cue / AV_v2 options from the config's [selectors] tables when present."""
    def from_cfg(name: str) -> dict:
        table = get(cfg, f"selectors.{name}") or {"base": name}
        spec = resolve_spec({"name": name, **copy.deepcopy(table)})
        return spec
    a_cue = from_cfg("A_cue")
    out = {"A_cue": a_cue, "AV_v2": from_cfg("AV_v2")}
    for lam in lambdas:
        pf = copy.deepcopy(a_cue)
        pf["options"] = {**pf.get("options", {}), "pause_visual_weight": lam}
        out[f"AV_pf{lam:g}"] = pf
    return out


def av_weight_grid(cfg: dict) -> dict[str, dict]:
    """A3: AV_v2 with visual-novelty weight x memory blend; the preset (vn 0.5, blend 0.25) keeps its plain name."""
    base = selectors(cfg, ())["AV_v2"]
    out = {}
    for vn in (0.25, 0.5, 1.0):
        for mb in (0.0, 0.25, 0.5):
            spec = copy.deepcopy(base)
            opts = spec.setdefault("options", {})
            opts["weights"] = {**opts.get("weights", {}), "vn": vn}
            opts["memory_blend"] = mb
            name = "AV_v2" if (vn, mb) == (0.5, 0.25) else f"AV_v2|vn{vn:g},mb{mb:g}"
            out[name] = spec
    return out


def variant_spec(base: dict, name: str, timing: dict) -> dict:
    spec = copy.deepcopy(base)
    spec["name"] = name
    spec["options"] = {**spec.get("options", {}), **copy.deepcopy(timing)}
    return spec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lambdas", default="0,0.25,0.5,1", help="AV_pf pause-visual weights")
    p.add_argument("--only", default=None, help="comma-separated variant-name prefixes (debugging)")
    p.add_argument("--limit", type=int, default=None, help="first N videos (debugging)")
    p.add_argument("--av-weight-grid", action="store_true", help="A3: sweep AV_v2 weights instead of the selector set")
    p.add_argument("--timings", default=None, help="comma-separated timing codes to keep (default: all)")
    args = p.parse_args()

    cfg = load_config(args.config)
    if get(cfg, "dataset.subset") != "dev" or get(cfg, "experiment.allow_test"):
        raise ConfigError("timing sweep runs on tuning memberships only (dataset.subset = dev, allow_test false)")
    tol = float(get(cfg, "selection.tolerance_seconds", 2.0))
    records = load_records(cfg)[: args.limit] if args.limit else load_records(cfg)

    contexts, skipped = [], {}
    t0 = time.time()
    for r in records:
        try:
            ctx, _ = load_context(r, cfg)
        except Exception as exc:  # report, never silently drop
            skipped[r.video_id] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        if not ctx.duration or ctx.ground_truth is None:
            skipped[r.video_id] = "no duration or ground truth"
            continue
        contexts.append((r.video_id, ctx, k_for(r, ctx.duration, cfg)))
    print(f"loaded {len(contexts)} videos ({len(skipped)} skipped) in {time.time() - t0:.0f} s", flush=True)

    lambdas = tuple(float(x) for x in args.lambdas.split(","))
    bases = av_weight_grid(cfg) if args.av_weight_grid else selectors(cfg, lambdas)
    keep = set(args.timings.split(",")) if args.timings else None
    variants = {f"{s}@{t}": variant_spec(base, f"{s}@{t}", timing)
                for s, base in bases.items() for t, timing in timings().items() if keep is None or t in keep}
    if args.only:
        prefixes = tuple(args.only.split(","))
        variants = {k: v for k, v in variants.items() if k.startswith(prefixes)}

    results: dict[str, dict] = {}
    for n, (name, spec) in enumerate(variants.items(), 1):
        t1 = time.time()
        per_video = {}
        for vid, ctx, k in contexts:
            sel = run_selector(spec, ctx, k)
            row = {"status": sel.status, "k": k, "picks": len(sel.times)}
            if sel.status in ("ok", "ok_degraded"):
                m = temporal_precision_recall_f1(sel.times, ctx.ground_truth, tol)
                row.update(f1=m["f1"], precision=m["precision"], recall=m["recall"])
                retime_stats = (sel.diagnostics or {}).get("retime")
                if retime_stats:
                    row["retime"] = retime_stats
            per_video[vid] = row
        scored = [r["f1"] for r in per_video.values() if "f1" in r]
        results[name] = {"spec": spec, "per_video": per_video,
                         "macro_f1": sum(scored) / len(scored) if scored else None, "n_scored": len(scored)}
        print(f"[{n}/{len(variants)}] {name}: macro F1 {results[name]['macro_f1']:.4f} over {len(scored)} "
              f"({time.time() - t1:.0f} s)", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"config": str(args.config), "complete": False, "skipped": skipped,
                                           "tolerance": tol, "results": results}) + "\n")
    args.output.write_text(json.dumps({"config": str(args.config), "complete": True, "skipped": skipped,
                                       "tolerance": tol, "timings": timings(), "results": results}) + "\n")
    print("SWEEP_DONE")


if __name__ == "__main__":
    main()
