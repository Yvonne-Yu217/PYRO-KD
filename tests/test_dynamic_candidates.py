"""Unit tests for shot-clamped, motion-aware dynamic candidate windowing."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from src.selection.dynamic_candidates import (
    DynamicWindowConfig,
    combined_motion_curve,
    dynamic_frame_window,
    generate_dynamic_candidates,
    pixel_motion_intensity,
    scene_segments,
)


def _write_synthetic_frames(root: Path, count: int, burst_index: int, cut_index: int) -> dict:
    """Create real JPEG frames at 2 fps with a brief motion burst and a shot cut."""
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(count):
        if i < cut_index:
            bg = (20, 20, 30)
        else:
            bg = (210, 210, 190)
        img = Image.new("RGB", (64, 48), color=bg)
        if i == burst_index:
            draw = ImageDraw.Draw(img)
            draw.rectangle((8, 8, 56, 40), fill=(255, 40, 40))
        path = frames_dir / f"{i:06d}.jpg"
        img.save(path, format="JPEG")
        frames.append({"index": i, "timestamp": round(i * 0.5, 4), "path": str(path)})
    return {"frames": frames}


class DynamicCandidateTests(unittest.TestCase):
    def test_pixel_motion_captures_off_grid_burst_and_clamps_to_shots(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 24s clip at 2 fps (48 frames); motion burst at frame 11 (t=5.5s, off legacy 4s centers 2,6,10),
            # shot cut at t=10.0s (frame 20).
            manifest = _write_synthetic_frames(Path(tmp), count=48, burst_index=11, cut_index=20)
            motion = pixel_motion_intensity([f["path"] for f in manifest["frames"]])
            self.assertEqual(motion[0], 0.0)
            self.assertGreater(motion[11], 0.15)
            self.assertGreater(motion[20], 0.50)

            cfg = DynamicWindowConfig(
                num_frames=4,
                min_window_seconds=1.5,
                max_window_seconds=3.0,
                min_separation_seconds=1.5,
                max_gap_seconds=6.0,
                motion_source="pixel_diff",
            )
            candidates = generate_dynamic_candidates(
                manifest,
                duration=24.0,
                visual_features={"shots": [10.0], "novelty": [0.0] * 48},
                config=cfg,
            )
            self.assertTrue(any(abs(c["event_time"] - 5.5) <= 0.6 and c["trigger"] == "motion_peak" for c in candidates))
            self.assertTrue(any(c["trigger"] == "coverage_fill" for c in candidates))

            for c in candidates:
                s0, s1 = c["scene_bounds"]
                self.assertEqual(len(c["frames"]), 4)
                self.assertGreaterEqual(c["window_start"], s0 - 1e-6)
                self.assertLessEqual(c["window_end"], s1 + 1e-6)
                for ft in c["frame_times"]:
                    self.assertGreaterEqual(ft, s0 - 1e-6)
                    self.assertLessEqual(ft, s1 + 1e-6)

            peak_cand = min(candidates, key=lambda c: abs(c["event_time"] - 5.5))
            quiet_cand = next(c for c in candidates if c["trigger"] == "coverage_fill")
            self.assertLessEqual(peak_cand["window_span_seconds"], quiet_cand["window_span_seconds"])

    def test_scene_segments_and_dynamic_window_clamping(self):
        self.assertEqual(scene_segments(20.0, [5.0, 12.5, -1.0, 25.0]), [(0.0, 5.0), (5.0, 12.5), (12.5, 20.0)])
        manifest = {
            "frames": [{"index": i, "timestamp": i * 0.5, "path": f"f{i}.jpg"} for i in range(20)]
        }
        frames, ws, we = dynamic_frame_window(
            manifest, center=4.8, scene_start=0.0, scene_end=5.0, num_frames=4, span_seconds=2.5
        )
        self.assertEqual((ws, we), (2.5, 5.0))
        self.assertTrue(all(f.timestamp <= 5.0 for f in frames))

    def test_hybrid_falls_back_to_visual_novelty_when_images_unavailable(self):
        manifest = {
            "frames": [{"index": i, "timestamp": i * 0.5, "path": f"/nonexistent/{i}.jpg"} for i in range(24)]
        }
        novelty = [0.05] * 24
        novelty[7] = 0.90  # t=3.5s
        candidates = generate_dynamic_candidates(
            manifest,
            duration=12.0,
            visual_features={"shots": [6.0], "novelty": novelty},
            config=DynamicWindowConfig(motion_source="hybrid", min_separation_seconds=1.5),
        )
        self.assertTrue(any(abs(c["event_time"] - 3.5) <= 0.6 and c["trigger"] == "motion_peak" for c in candidates))

    def test_combined_motion_curve_validation(self):
        curve = combined_motion_curve([0.0, 1.0, 2.0], [0.0, 0.5, 1.0], [0.0, 1.0, 0.0], source="hybrid")
        self.assertEqual(len(curve), 3)
        with self.assertRaises(ValueError):
            combined_motion_curve([0.0, 1.0], None, [0.0, 1.0], source="pixel_diff")


if __name__ == "__main__":
    unittest.main()
