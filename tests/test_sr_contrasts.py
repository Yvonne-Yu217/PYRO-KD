"""Predeclared soundtrack-residual contrasts: clustered bootstrap, Wilcoxon, Holm."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.analyze_sr_contrasts import clustered_bootstrap, holm, main


def videos(f1s, movies):
    return [{"video_id": f"v{i}", "group": m, "f1": f} for i, (f, m) in enumerate(zip(f1s, movies))]


class ContrastTests(unittest.TestCase):
    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(holm([None, 0.02]), [None, 0.02])

    def test_clustered_bootstrap_keeps_movies_together(self):
        lo, hi = clustered_bootstrap({"m1": [1.0, 1.0], "m2": [1.0]}, resamples=200)
        self.assertEqual((lo, hi), (1.0, 1.0))
        lo, hi = clustered_bootstrap({"m1": [0.0], "m2": [1.0]}, resamples=2000)
        self.assertEqual((lo, hi), (0.0, 1.0))

    def test_script(self):
        movies = ["a", "a", "b", "b", "c", "c"]
        runs = {"V_sr_flat": {"videos": videos([0.4] * 6, movies)},
                "AV_sr_flat": {"videos": videos([0.5, 0.6, 0.5, 0.45, 0.5, 0.55], movies)},
                "AV_sr_hier": {"videos": videos([0.5, 0.6, 0.5, 0.45, 0.5, 0.55], movies)},
                "AV_v2": {"videos": videos([0.5] * 5 + [None], movies)}}
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "m.json", Path(tmp) / "o.json"
            src.write_text(json.dumps({"runs": runs}))
            self.assertEqual(main(["--metrics", str(src), "--out", str(out), "--resamples", "500"]), 0)
            rows = json.loads(out.read_text())["contrasts"]
        first, second, third = rows
        self.assertEqual((first["n_clips"], first["n_movies"]), (6, 3))
        self.assertAlmostEqual(first["mean_diff"], 0.1166666, places=5)
        self.assertGreater(first["ci95"][0], 0)
        self.assertEqual((second["mean_diff"], second["wilcoxon_p"]), (0.0, None))
        self.assertEqual(third["n_clips"], 5)
        for row in (first, third):
            self.assertGreaterEqual(row["p_holm"], row["wilcoxon_p"])


if __name__ == "__main__":
    unittest.main()
