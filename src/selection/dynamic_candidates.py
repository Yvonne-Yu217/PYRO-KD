"""Dynamic event-aligned candidate windowing using shot boundaries and motion peaks.

Replaces the rigid fixed-stride / fixed-span grid with:
1. Shot boundary partitioning (from cached PySceneDetect shots or lazy detection),
2. Frame-to-frame motion intensity + optional CLIP visual novelty peaks,
3. Shot-clamped adaptive frame windows (tighter around sharp motion peaks,
   wider around quiet anchors) with bounded coverage fill across long stretches.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
from typing import Any, Callable, Sequence

from src.utils.media import FrameEntry


@dataclass(frozen=True)
class DynamicWindowConfig:
    """Configuration for shot-clamped, motion-aware candidate extraction."""

    num_frames: int = 4
    min_window_seconds: float = 1.5
    max_window_seconds: float = 3.0
    min_separation_seconds: float = 1.5
    max_gap_seconds: float = 6.0
    peak_z_threshold: float = 0.75
    min_peak_score: float = 0.15
    shot_threshold: float = 27.0
    shot_min_scene_seconds: float = 1.0
    motion_source: str = "hybrid"  # "hybrid" | "pixel_diff" | "visual_novelty"

    def __post_init__(self) -> None:
        if isinstance(self.num_frames, bool) or self.num_frames < 1:
            raise ValueError("num_frames must be a positive integer")
        if not math.isfinite(self.min_window_seconds) or self.min_window_seconds <= 0:
            raise ValueError("min_window_seconds must be positive and finite")
        if not math.isfinite(self.max_window_seconds) or self.max_window_seconds < self.min_window_seconds:
            raise ValueError("max_window_seconds must be finite and >= min_window_seconds")
        if not math.isfinite(self.min_separation_seconds) or self.min_separation_seconds <= 0:
            raise ValueError("min_separation_seconds must be positive and finite")
        if not math.isfinite(self.max_gap_seconds) or self.max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be positive and finite")
        if not math.isfinite(self.peak_z_threshold) or self.peak_z_threshold < 0:
            raise ValueError("peak_z_threshold must be finite and non-negative")
        if not math.isfinite(self.min_peak_score) or not 0.0 <= self.min_peak_score <= 1.0:
            raise ValueError("min_peak_score must be in [0.0, 1.0]")
        if self.motion_source not in ("hybrid", "pixel_diff", "visual_novelty"):
            raise ValueError("motion_source must be 'hybrid', 'pixel_diff', or 'visual_novelty'")


def _load_gray_pixels(path: str | Path, target_size: tuple[int, int]) -> list[int] | Any:
    """Decode one frame as resized grayscale pixels via cv2 or PIL."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"frame file not found: {path}")
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cv2 failed to decode image: {path}")
        return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    except ImportError:
        pass

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - PIL or cv2 expected when decoding JPEGs
        raise ImportError("pixel_motion_intensity requires opencv-python or Pillow") from exc

    try:
        with Image.open(file_path) as handle:
            gray = handle.convert("L").resize(target_size)
            try:
                import numpy as np

                return np.asarray(gray, dtype=np.int16)
            except ImportError:
                return list(gray.tobytes())
    except Exception as exc:
        raise ValueError(f"failed to decode frame image {path}: {exc}") from exc


def _frame_l1_diff(prev_buf: Any, cur_buf: Any) -> float:
    if isinstance(prev_buf, list) and isinstance(cur_buf, list):
        if not prev_buf:
            return 0.0
        total = sum(abs(a - b) for a, b in zip(prev_buf, cur_buf))
        return float(total) / (len(prev_buf) * 255.0)
    import numpy as np

    diff = np.abs(cur_buf.astype(np.int16) - prev_buf.astype(np.int16))
    return float(diff.mean() / 255.0)


def pixel_motion_intensity(
    frame_paths: Sequence[str | Path],
    target_size: tuple[int, int] = (160, 90),
) -> list[float]:
    """Normalized frame-to-frame luminance change in [0.0, 1.0]. First frame is 0.0."""
    if not frame_paths:
        return []
    prev = _load_gray_pixels(frame_paths[0], target_size)
    scores = [0.0]
    for path in frame_paths[1:]:
        cur = _load_gray_pixels(path, target_size)
        scores.append(max(0.0, min(1.0, _frame_l1_diff(prev, cur))))
        prev = cur
    return scores


def _robust_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    floats = [max(0.0, float(v)) for v in values]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("motion curve values must be finite")
    scale = max(floats)
    if scale <= 0.0:
        return [0.0] * len(floats)
    return [min(1.0, v / scale) for v in floats]


def combined_motion_curve(
    frame_times: Sequence[float],
    pixel_motion: Sequence[float] | None,
    visual_novelty: Sequence[float] | None,
    source: str = "hybrid",
) -> list[float]:
    """Normalize and combine pixel-motion and CLIP-novelty signals onto [0, 1]."""
    if source not in ("hybrid", "pixel_diff", "visual_novelty"):
        raise ValueError(f"unknown motion source: {source!r}")
    n = len(frame_times)
    if n == 0:
        return []
    if pixel_motion is not None and len(pixel_motion) != n:
        raise ValueError(f"pixel_motion length {len(pixel_motion)} != {n}")
    if visual_novelty is not None and len(visual_novelty) != n:
        raise ValueError(f"visual_novelty length {len(visual_novelty)} != {n}")

    if source == "pixel_diff":
        if pixel_motion is None:
            raise ValueError("pixel_diff motion_source requires pixel_motion values")
        return _robust_normalize(pixel_motion)
    if source == "visual_novelty":
        if visual_novelty is None:
            raise ValueError("visual_novelty motion_source requires visual_novelty values")
        return _robust_normalize(visual_novelty)

    # hybrid
    if pixel_motion is not None and visual_novelty is not None:
        p = _robust_normalize(pixel_motion)
        v = _robust_normalize(visual_novelty)
        return [0.5 * a + 0.5 * b for a, b in zip(p, v)]
    if pixel_motion is not None:
        return _robust_normalize(pixel_motion)
    if visual_novelty is not None:
        return _robust_normalize(visual_novelty)
    raise ValueError("hybrid motion_source requires pixel_motion or visual_novelty")


def scene_segments(duration: float, shots: Sequence[float]) -> list[tuple[float, float]]:
    """Partition [0.0, duration] into contiguous shot-bounded intervals."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    cuts = sorted(
        {
            round(float(t), 6)
            for t in shots
            if math.isfinite(float(t)) and 1e-4 < float(t) < duration - 1e-4
        }
    )
    points = [0.0, *cuts, float(duration)]
    segments: list[tuple[float, float]] = []
    for a, b in zip(points, points[1:]):
        if b - a > 1e-6:
            segments.append((a, b))
    return segments or [(0.0, float(duration))]


def detect_scene_boundaries(
    manifest: dict[str, Any],
    visual_features: dict[str, Any] | None = None,
    config: DynamicWindowConfig | None = None,
    detect_fn: Callable[[str, float, float], list[float]] | None = None,
) -> list[float]:
    """Return shot boundary timestamps (seconds), preferring cached visual_features."""
    cfg = config or DynamicWindowConfig()
    if visual_features is not None and isinstance(visual_features.get("shots"), list):
        return [float(t) for t in visual_features["shots"] if math.isfinite(float(t))]
    source = manifest.get("source")
    if detect_fn is not None:
        return [float(t) for t in detect_fn(str(source or ""), cfg.shot_threshold, cfg.shot_min_scene_seconds)]
    if isinstance(source, str) and source and Path(source).is_file():
        from src.utils.visual_features import detect_shots

        return [float(t) for t in detect_shots(source, cfg.shot_threshold, cfg.shot_min_scene_seconds)]
    return []


def dynamic_frame_window(
    manifest: dict[str, Any],
    center: float,
    scene_start: float,
    scene_end: float,
    num_frames: int = 4,
    span_seconds: float = 2.0,
) -> tuple[list[FrameEntry], float, float]:
    """Sample `num_frames` frames centered near `center`, strictly clamped inside [scene_start, scene_end]."""
    all_frames = [FrameEntry(**f) for f in manifest.get("frames", [])]
    if not all_frames:
        raise ValueError("manifest has no cached frames")
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    in_scene = [f for f in all_frames if scene_start - 1e-6 <= f.timestamp <= scene_end + 1e-6]
    pool = in_scene if in_scene else [min(all_frames, key=lambda f: abs(f.timestamp - center))]

    scene_len = max(0.0, scene_end - scene_start)
    effective_span = min(max(0.0, span_seconds), scene_len)
    if effective_span <= 1e-6:
        win_start = win_end = min(max(center, scene_start), scene_end)
    else:
        win_start = max(scene_start, min(center - effective_span / 2.0, scene_end - effective_span))
        win_end = min(scene_end, win_start + effective_span)

    if num_frames == 1 or win_end - win_start <= 1e-6:
        targets = [min(max(center, win_start), win_end)] * num_frames
    else:
        step = (win_end - win_start) / (num_frames - 1)
        targets = [win_start + i * step for i in range(num_frames)]

    chosen = [min(pool, key=lambda f, tgt=t: (abs(f.timestamp - tgt), f.index)) for t in targets]
    return chosen, round(win_start, 4), round(win_end, 4)


def _adaptive_span(motion_score: float, cfg: DynamicWindowConfig) -> float:
    """Tighter windows for sharp motion peaks, wider windows for quiet anchors."""
    peak_knee = 0.65
    if motion_score >= peak_knee:
        return cfg.min_window_seconds
    ratio = max(0.0, motion_score) / peak_knee
    return cfg.max_window_seconds - ratio * (cfg.max_window_seconds - cfg.min_window_seconds)


def _local_motion_peaks(
    indices: Sequence[int],
    times: Sequence[float],
    curve: Sequence[float],
    cfg: DynamicWindowConfig,
) -> list[tuple[float, str, float]]:
    if not indices:
        return []
    values = [curve[i] for i in indices]
    med = float(median(values))
    mad = float(median([abs(v - med) for v in values]))
    threshold = max(cfg.min_peak_score, med + cfg.peak_z_threshold * mad)

    peak_indices: list[int] = []
    for pos, idx in enumerate(indices):
        val = curve[idx]
        if val < threshold:
            continue
        left_ok = pos == 0 or val >= curve[indices[pos - 1]]
        right_ok = pos == len(indices) - 1 or val > curve[indices[pos + 1]]
        if pos == len(indices) - 1 and len(indices) > 1:
            right_ok = val > curve[indices[pos - 1]]
        if left_ok and right_ok:
            peak_indices.append(idx)

    selected: list[tuple[float, str, float]] = []
    for idx in sorted(peak_indices, key=lambda i: (-curve[i], times[i])):
        t = times[idx]
        if all(abs(t - prev_t) >= cfg.min_separation_seconds for prev_t, _, _ in selected):
            selected.append((t, "motion_peak", curve[idx]))
    return selected


def _score_near(times: Sequence[float], curve: Sequence[float], t: float) -> float:
    i = bisect.bisect_left(times, t)
    near = [j for j in (i - 1, i) if 0 <= j < len(times)]
    best = min(near, key=lambda j: abs(times[j] - t))
    return float(curve[best])


def generate_dynamic_candidates(
    manifest: dict[str, Any],
    duration: float,
    visual_features: dict[str, Any] | None = None,
    config: DynamicWindowConfig | None = None,
    detect_fn: Callable[[str, float, float], list[float]] | None = None,
    motion_fn: Callable[[Sequence[str]], Sequence[float]] | None = None,
) -> list[dict[str, Any]]:
    """Generate shot-bounded, motion-peak-aligned candidate windows for one video."""
    cfg = config or DynamicWindowConfig()
    frames = manifest.get("frames") or []
    if not frames:
        raise ValueError("manifest has no cached frames")
    frame_times = [float(f["timestamp"]) for f in frames]
    frame_paths = [str(f["path"]) for f in frames]

    novelty = None
    if visual_features is not None and isinstance(visual_features.get("novelty"), list):
        if len(visual_features["novelty"]) == len(frames):
            novelty = [float(v) for v in visual_features["novelty"]]

    pixel_motion = None
    if motion_fn is not None:
        pixel_motion = [float(v) for v in motion_fn(frame_paths)]
    elif cfg.motion_source in ("hybrid", "pixel_diff"):
        try:
            pixel_motion = pixel_motion_intensity(frame_paths)
        except (ValueError, OSError, ImportError):
            if cfg.motion_source == "pixel_diff" or novelty is None:
                raise

    motion_curve = combined_motion_curve(
        frame_times, pixel_motion, novelty, source=cfg.motion_source
    )
    shots = detect_scene_boundaries(manifest, visual_features=visual_features, config=cfg, detect_fn=detect_fn)
    segments = scene_segments(duration, shots)

    raw_anchors: list[tuple[float, str, float, float, float]] = []
    for scene_start, scene_end in segments:
        scene_indices = [
            i for i, t in enumerate(frame_times) if scene_start - 1e-6 <= t <= scene_end + 1e-6
        ]
        anchors = _local_motion_peaks(scene_indices, frame_times, motion_curve, cfg)

        onset_t = min(scene_end - 1e-3, scene_start + min(1.0, (scene_end - scene_start) / 2.0))
        onset_t = max(scene_start, onset_t)
        if all(abs(onset_t - t) >= cfg.min_separation_seconds for t, _, _ in anchors):
            anchors.append((onset_t, "scene_onset", _score_near(frame_times, motion_curve, onset_t)))

        anchors.sort(key=lambda item: item[0])
        # Fill long gaps between anchors (and trailing quiet stretch at scene end).
        filled = list(anchors)
        edges = [a[0] for a in anchors] + [scene_end]
        for left_t, right_t in zip(edges, edges[1:]):
            gap = right_t - left_t
            if gap > cfg.max_gap_seconds:
                n_fills = math.ceil(gap / cfg.max_gap_seconds) - 1
                for step_idx in range(1, n_fills + 1):
                    fill_t = left_t + gap * step_idx / (n_fills + 1)
                    if (
                        scene_start <= fill_t < scene_end
                        and all(abs(fill_t - existing[0]) >= cfg.min_separation_seconds for existing in filled)
                    ):
                        filled.append((fill_t, "coverage_fill", _score_near(frame_times, motion_curve, fill_t)))
        filled.sort(key=lambda item: item[0])
        for t, trigger, mscore in filled:
            raw_anchors.append((t, trigger, mscore, scene_start, scene_end))

    raw_anchors.sort(key=lambda item: item[0])
    candidates: list[dict[str, Any]] = []
    for event_time, trigger, mscore, scene_start, scene_end in raw_anchors:
        span = _adaptive_span(mscore, cfg)
        window_frames, win_start, win_end = dynamic_frame_window(
            manifest,
            center=event_time,
            scene_start=scene_start,
            scene_end=scene_end,
            num_frames=cfg.num_frames,
            span_seconds=span,
        )
        candidates.append(
            {
                "event_time": round(min(duration - 0.001, max(0.0, float(event_time))), 4),
                "frames": [f.path for f in window_frames],
                "frame_times": [f.timestamp for f in window_frames],
                "window_start": win_start,
                "window_end": win_end,
                "window_span_seconds": round(win_end - win_start, 4),
                "scene_bounds": [round(scene_start, 4), round(scene_end, 4)],
                "trigger": trigger,
                "motion_score": round(float(mscore), 4),
            }
        )
    return candidates
