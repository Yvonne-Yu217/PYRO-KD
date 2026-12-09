import unittest

from src.selection import retime as rt
from src.selection import two_stage
from src.selection.cues import CueBundle


GAPS = [(10.0, 20.0), (30.0, 32.0)]


class TargetTimeTest(unittest.TestCase):
    def test_delay_and_fraction_stay_inside_feasible_part(self):
        # min_words 3 -> 1 s reserved at the end: feasible [10, 19]
        self.assertEqual(rt.target_time(10.5, GAPS[0], {"mode": "delay", "seconds": 4}, 3), 14.0)
        self.assertEqual(rt.target_time(10.5, GAPS[0], {"mode": "delay", "seconds": 30}, 3), 19.0)
        self.assertEqual(rt.target_time(10.5, GAPS[0], {"mode": "fraction", "value": 0.25}, 3), 12.5)

    def test_no_room_returns_none(self):
        self.assertIsNone(rt.target_time(30.5, (30.0, 30.5), {"mode": "delay", "seconds": 1}, 3))

    def test_visual_prefers_shot_cut_then_novelty_peak(self):
        grid = [float(i) for i in range(40)]
        vn = [0.0] * 40
        vn[13] = 0.9
        vn[16] = 0.5
        spec = {"mode": "visual", "window": 8}
        self.assertEqual(rt.target_time(10.0, GAPS[0], spec, 3, grid, vn, shots=[16.0, 25.0]), 16.0)
        self.assertEqual(rt.target_time(10.0, GAPS[0], spec, 3, grid, vn, shots=[]), 13.0)
        self.assertEqual(rt.target_time(10.0, GAPS[0], spec, 3), 12.0)  # no visual: fallback s + 2

    def test_delay_visual_searches_after_delay(self):
        grid = [float(i) for i in range(40)]
        vn = [0.0] * 40
        vn[11] = 1.0
        vn[15] = 0.4
        self.assertEqual(rt.target_time(10.0, GAPS[0], {"mode": "delay_visual", "seconds": 2}, 3, grid, vn), 15.0)


class RetimeTest(unittest.TestCase):
    def test_outside_gap_and_separation_keep_original(self):
        times, stats = rt.retime([5.0, 10.5, 14.5], GAPS, {"mode": "delay", "seconds": 4}, 3, 2.0)
        # 5.0 is outside any gap; 10.5 -> 14.0 collides with 14.5 (kept); 14.5 -> 14.0 collides with 10.5? no: 10.5 kept
        self.assertEqual(times[0], 5.0)
        self.assertEqual(stats["outside_gap"], 1)
        self.assertTrue(all(abs(a - b) >= 2.0 for i, a in enumerate(times) for b in times[i + 1:]))

    def test_off_is_identity(self):
        self.assertEqual(rt.retime([1.0, 2.0], GAPS, None, 3, 2.0)[0], [1.0, 2.0])

    def test_validate(self):
        for bad in ({"mode": "x"}, {"mode": "delay", "seconds": -1}, {"mode": "fraction", "value": 2}):
            with self.assertRaises(ValueError):
                rt.validate(bad)
        with self.assertRaises(ValueError):
            two_stage.merge_config({"pause_visual_weight": -1})


def _bundle(with_vn: bool) -> CueBundle:
    grid = [i * 0.5 for i in range(121)]  # 60 s
    b = CueBundle(duration=60.0, hop=0.5, grid=grid)
    b.speech = [(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)]
    b.gaps = [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]
    b.nse = {"music": [0.0] * 121}
    b.nse["music"][24] = 0.8   # 12 s
    b.nse["music"][64] = 0.6   # 32 s
    if with_vn:
        b.vn = [0.0] * 121
        b.vn[34] = 1.0  # 17 s
        b.vn[106] = 0.9  # 53 s
    return b


class SelectorIntegrationTest(unittest.TestCase):
    OPTIONS = {"weights": {"vn": 0.0, "av_disagreement": 0.0}, "candidate_streams": ["nse", "sc"],
               "diversity": "mmr"}

    def test_retime_moves_picks_inside_their_pause(self):
        base = two_stage.select(_bundle(False), 2, self.OPTIONS)
        moved = two_stage.select(_bundle(False), 2, {**self.OPTIONS, "retime": {"mode": "delay", "seconds": 3}})
        self.assertEqual(len(base.times), len(moved.times))
        for t in moved.times:
            self.assertTrue(any(s <= t <= e for s, e in [(10, 20), (30, 40), (50, 60)]))
        self.assertIn("retime", moved.diagnostics)

    def test_visual_bundle_only_changes_selection_when_asked(self):
        plain = two_stage.select(_bundle(False), 2, self.OPTIONS)
        with_visual_unused = two_stage.select(_bundle(False), 2, self.OPTIONS, visual=_bundle(True))
        self.assertEqual(plain.times, with_visual_unused.times)
        visual_retimed = two_stage.select(_bundle(False), 2, {**self.OPTIONS, "retime": {"mode": "visual", "window": None}},
                                          visual=_bundle(True))
        self.assertIn(17.0, visual_retimed.times)

    def test_pause_visual_weight_prefers_visually_strong_pause(self):
        opts = {**self.OPTIONS, "pause_visual_weight": 1.0}
        picked = two_stage.select(_bundle(False), 1, opts, visual=_bundle(True))
        self.assertTrue(10.0 <= picked.times[0] <= 20.0 or 50.0 <= picked.times[0] <= 60.0)


class SpecUsesVisualTest(unittest.TestCase):
    """The experiment runner loads visual features only when spec_uses_visual says so."""

    def test_pause_bonus_and_visual_retime_need_vision(self):
        from src.selection.registry import spec_uses_visual
        a_cue = {"name": "x", "base": "A_cue"}
        self.assertFalse(spec_uses_visual(a_cue))
        self.assertFalse(spec_uses_visual({**a_cue, "options": {"retime": {"mode": "delay", "seconds": 1}}}))
        self.assertTrue(spec_uses_visual({**a_cue, "options": {"pause_visual_weight": 0.25}}))
        self.assertTrue(spec_uses_visual({**a_cue, "options": {"retime": {"mode": "visual", "window": 4}}}))
        self.assertTrue(spec_uses_visual({**a_cue, "options": {"retime": {"mode": "delay_visual", "seconds": 1}}}))


if __name__ == "__main__":
    unittest.main()
