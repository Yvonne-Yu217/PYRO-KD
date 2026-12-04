"""Soundtrack-residual selectors (V_sr, A_sr, AV_sr): scoring, allocation and registry wiring.

Synthetic embeddings and tagger posteriors only; the selection logic itself is not mocked.
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.selection import soundtrack_residual as sr
from src.selection.registry import SelectionContext, resolve_spec, run_selector, spec_uses_visual
from tests.test_selection_core import cues, vad

DIMS = 8


def small_config():
    cfg = sr.load_config()
    cfg = json.loads(json.dumps(cfg))
    cfg["concepts"] = [
        {"id": "gun", "group": "high", "prompt": "a gun", "sounds": ["Gunshot, gunfire"]},
        {"id": "kiss", "group": "high", "prompt": "a kiss", "sounds": []},
        {"id": "talk", "group": "low", "prompt": "talking", "sounds": []},
    ]
    return cfg


def bank():
    return np.eye(3, DIMS, dtype=np.float32)  # concept i is axis i


def frames(duration, layout, fps=1.0):
    """layout: list of (start, end, concept index); other frames point at 'talk' (index 2)."""
    times = [float(i) / fps for i in range(int(duration * fps) + 1)]
    emb = np.zeros((len(times), DIMS), dtype=np.float32)
    for j, t in enumerate(times):
        idx = 2
        for s, e, c in layout:
            if s <= t < e:
                idx = c
        emb[j, idx] = 1.0
        emb[j, 7] = 0.05 * (j % 3)  # small jitter so MMR similarities are not all identical
        emb[j] /= np.linalg.norm(emb[j])
    return {"frame_times": times, "novelty": [0.0] * len(times), "shots": []}, emb


def tagger(duration, gunshot_spans=()):
    times = [float(t) for t in range(int(duration) + 1)]
    post = [[0.9 if any(s <= t < e for s, e in gunshot_spans) else 0.0, 0.01] for t in times]
    return {"model": "test", "times": times, "labels": ["Gunshot, gunfire", "Music"], "posteriors": post}


def bundle_for(duration, speech, layout, gun_audio=(), visual_on=True):
    from src.selection.cues import build_cue_bundle

    vis, emb = frames(duration, layout)
    ac = cues()
    ac["tagger"] = tagger(duration, gun_audio)
    b = build_cue_bundle(duration, vad(speech, duration), ac, vis if visual_on else None, emb if visual_on else None)
    return b, ac


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = small_config()

    def test_concept_probabilities_are_a_softmax(self):
        p = sr.concept_probabilities(bank()[:2], bank(), 100.0)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-6)
        self.assertGreater(p[0, 0], 0.99)

    def test_v_sr_prefers_high_priority_content_over_talking(self):
        # Silence everywhere; frames 10-14 show a kiss, the rest a talking face.
        b, ac = bundle_for(40.0, [], [(10.0, 15.0, 1)])
        res = sr.select("V_sr", b, 1, self.cfg, bank(), ac)
        self.assertEqual(res.status, "ok")
        self.assertTrue(10.0 <= res.times[0] < 15.0, res.times)
        self.assertEqual(res.selected[0]["components"]["sr"]["top_concept"], "kiss")

    def test_av_sr_discounts_a_visual_fact_the_soundtrack_conveys(self):
        # Gun on screen at 5-9 s with an audible gunshot; kiss at 25-29 s in silence.
        b, ac = bundle_for(40.0, [], [(5.0, 10.0, 0), (25.0, 30.0, 1)], gun_audio=[(5.0, 10.0)])
        v = sr.select("V_sr", b, 1, self.cfg, bank(), ac)
        av = sr.select("AV_sr", b, 1, self.cfg, bank(), ac)
        self.assertTrue(5.0 <= v.times[0] < 10.0 or 25.0 <= v.times[0] < 30.0)
        self.assertTrue(25.0 <= av.times[0] < 30.0, av.times)
        terms = sr.generate("AV_sr", b, self.cfg, bank(), ac)[0]
        gun = [c for c in terms if 5.0 <= c.event_time < 10.0]
        self.assertTrue(all(c.components["sr"]["explained"] > 0.9 for c in gun))
        self.assertEqual(gun[0].components["sr"]["top_sound"], "gun")

    def test_av_sr_equals_v_sr_without_any_matching_sound(self):
        b, ac = bundle_for(40.0, [], [(5.0, 10.0, 0), (25.0, 30.0, 1)])
        v = sr.select("V_sr", b, 3, self.cfg, bank(), ac)
        av = sr.select("AV_sr", b, 3, self.cfg, bank(), ac)
        self.assertEqual(v.times, av.times)

    def test_a_sr_is_audio_only_and_prefers_uninformative_audio(self):
        # Speech 0-20 s, a gunshot at 22-26 s, quiet ambience 30-40 s.
        b, ac = bundle_for(40.0, [(0.0, 20.0)], [], gun_audio=[(22.0, 26.0)], visual_on=False)
        res = sr.select("A_sr", b, 1, self.cfg, None, ac)
        self.assertEqual(res.status, "ok")
        self.assertGreaterEqual(res.times[0], 27.0)  # last gunshot posterior is at 25 s; window 1.5 s
        self.assertEqual(res.selected[0]["components"]["sr"]["importance"], 0.0)

    def test_visual_variant_without_embeddings_reports_missing(self):
        b, ac = bundle_for(40.0, [], [], visual_on=False)
        self.assertEqual(sr.select("V_sr", b, 2, self.cfg, bank(), ac).status, "missing_visual_features")

    def test_placements_respect_gaps_and_t_min(self):
        speech = [(0.0, 8.0), (12.0, 20.0), (26.0, 33.0)]
        b, ac = bundle_for(60.0, speech, [(14.0, 18.0, 1), (40.0, 50.0, 0)])
        for budget in ("flat", "hierarchical"):
            res = sr.select("AV_sr", b, 6, self.cfg, bank(), ac, budget)
            times = res.times
            self.assertLessEqual(len(times), 6)
            self.assertTrue(all(y - x >= 2.0 - 1e-9 for x, y in zip(times, times[1:])), times)
            for t in times:
                self.assertTrue(any(g0 <= t <= g1 for g0, g1 in b.gaps), (budget, t, b.gaps))

    def test_deterministic(self):
        b, ac = bundle_for(90.0, [(10.0, 30.0)], [(40.0, 60.0, 1)])
        a1 = sr.select("AV_sr", b, 5, self.cfg, bank(), ac, "hierarchical").times
        a2 = sr.select("AV_sr", b, 5, self.cfg, bank(), ac, "hierarchical").times
        self.assertEqual(a1, a2)


class AllocationTests(unittest.TestCase):
    def test_one_slot_per_bin_before_mass(self):
        self.assertEqual(sr.allocate([10.0, 0.1, 0.1], [5, 5, 5], 3), [1, 1, 1])

    def test_mass_proportional_remainder_and_capacity(self):
        q = sr.allocate([6.0, 2.0, 0.0], [10, 1, 10], 8)
        self.assertEqual(sum(q), 8)
        self.assertEqual(q[1], 1)
        self.assertGreater(q[0], q[2])

    def test_more_bins_than_slots_goes_by_mass(self):
        self.assertEqual(sr.allocate([1.0, 3.0, 2.0], [2, 2, 2], 2), [0, 1, 1])

    def test_capacity_bounds_total(self):
        self.assertEqual(sum(sr.allocate([1.0, 1.0], [1, 0], 5)), 1)

    def test_hierarchical_spreads_picks_across_bins(self):
        cfg = small_config()
        # All high-priority content is in the first 30 s; flat should concentrate there.
        b, ac = bundle_for(90.0, [], [(0.0, 30.0, 1)])
        flat = sr.select("V_sr", b, 6, cfg, bank(), ac, "flat")
        hier = sr.select("V_sr", b, 6, cfg, bank(), ac, "hierarchical")
        self.assertGreater(sum(t < 30 for t in flat.times), sum(t < 30 for t in hier.times))
        self.assertEqual({0, 1, 2}, {int(t // 30) for t in hier.times})
        self.assertEqual([x["quota"] for x in hier.diagnostics["bins"]], [x["picked"] for x in hier.diagnostics["bins"]])


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = small_config()
        self.cfg_path = Path(self.tmp.name) / "sr.json"
        self.cfg_path.write_text(json.dumps(self.cfg))
        self.bank_path = Path(self.tmp.name) / "bank.npz"
        np.savez(self.bank_path, embeddings=bank(), identity=np.array(sr.bank_identity(self.cfg)))

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, variant, budget="flat", **extra):
        options = {"variant": variant, "config": str(self.cfg_path), "concept_bank": str(self.bank_path),
                   "config_identity": sr.config_identity(self.cfg), **extra}
        return {"name": f"{variant}_{budget}", "kind": "soundtrack_residual", "budget": budget, "options": options}

    def context(self, visual_on=True):
        vis, emb = frames(60.0, [(20.0, 30.0, 1)])
        ac = cues()
        ac["tagger"] = tagger(60.0)
        return SelectionContext("vid", 60.0, vad([(0.0, 10.0)], 60.0), ac,
                                vis if visual_on else None, emb if visual_on else None)

    def test_runs_all_variants_and_budgets(self):
        for variant in sr.VARIANTS:
            for budget in ("flat", "hierarchical"):
                sel = run_selector(self.spec(variant, budget), self.context(), 4)
                self.assertEqual(sel.status, "ok", (variant, budget, sel.diagnostics))
                self.assertLessEqual(len(sel.times), 4)
                self.assertEqual(sel.diagnostics["budget"], budget)

    def test_a_sr_does_not_need_or_read_visual_inputs(self):
        self.assertFalse(spec_uses_visual(self.spec("A_sr")))
        self.assertTrue(spec_uses_visual(self.spec("AV_sr")))
        with_visual = run_selector(self.spec("A_sr"), self.context(True), 4).times
        without = run_selector(self.spec("A_sr"), self.context(False), 4).times
        self.assertEqual(with_visual, without)

    def test_stale_config_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            run_selector(self.spec("V_sr", config_identity="stale"), self.context(), 3)

    def test_bank_built_for_other_prompts_is_rejected(self):
        np.savez(self.bank_path, embeddings=bank(), identity=np.array("other"))
        with self.assertRaises(ValueError):
            run_selector(self.spec("V_sr"), self.context(), 3)

    def test_spec_validation(self):
        with self.assertRaises(ValueError):
            resolve_spec({"name": "x", "kind": "soundtrack_residual", "options": {"variant": "nope"}})
        with self.assertRaises(ValueError):
            resolve_spec({**self.spec("V_sr"), "budget": "weird"})
        merged = resolve_spec({"name": "y", "base": "AV_sr", "options": {"concept_bank": "b.npz"}})
        self.assertEqual(merged["options"]["variant"], "AV_sr")

    def test_default_config_bank_identity_is_stable(self):
        cfg = sr.load_config()
        self.assertEqual(len(sr.concept_prompts(cfg)), len(cfg["concepts"]))
        self.assertEqual(sr.bank_identity(cfg), sr.bank_identity(json.loads(json.dumps(cfg))))


if __name__ == "__main__":
    unittest.main()
