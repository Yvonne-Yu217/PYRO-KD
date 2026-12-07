import unittest

import numpy as np

from src.selection.information_value import select
from src.selection.occurrence_information import OccurrenceObjective
from src.selection.semantic_information import SemanticObjective
from tests.test_semantic_information import candidate


class OccurrenceInformationTests(unittest.TestCase):
    def test_later_occurrence_retains_value_after_same_earlier_description(self):
        cs = [candidate('early', 3), candidate('near', 4), candidate('late', 123)]
        vectors = {c['id']: [1, 0] for c in cs}
        old = SemanticObjective(cs, vectors, kind='coverage', audio_penalty=False)
        new = OccurrenceObjective(cs, vectors, audio_penalty=False)
        old.remember(cs[0])
        new.remember(cs[0])
        self.assertAlmostEqual(old.score(cs[2]), 0)
        self.assertGreater(new.score(cs[2]), new.score(cs[1]))
        result = select(cs, k=2, duration=150, qa=True,
                        objective=OccurrenceObjective(cs, vectors, audio_penalty=False))
        self.assertIn('late', [c['id'] for c in result['selected']])

    def test_local_importance_changes_equal_size_cluster_choice(self):
        cs = [candidate('background', 3, 1), candidate('action', 3, 3)]
        vectors = {'background': [1, 0], 'action': [0, 1]}
        plain = OccurrenceObjective(cs, vectors, audio_penalty=False)
        weighted = OccurrenceObjective(cs, vectors, audio_penalty=False, weighted=True)
        self.assertEqual(plain.score(cs[0]), plain.score(cs[1]))
        self.assertGreater(weighted.score(cs[1]), weighted.score(cs[0]))

    def test_audio_unknown_does_not_become_covered(self):
        cs = [candidate('unknown', 3, coverage='unknown'),
              candidate('known', 100, coverage='full')]
        obj = OccurrenceObjective(cs, {'unknown': [1, 0], 'known': [0, 1]},
                                  audio_penalty=True, weighted=True)
        self.assertGreater(obj.score(cs[0]), 0)
        self.assertEqual(obj.score(cs[1]), 0)

    def test_temporal_kernel_cannot_bypass_speech_constraints(self):
        cs = [candidate('blocked', 30), candidate('feasible', 3)]
        obj = OccurrenceObjective(cs, {c['id']: [1, 0] for c in cs}, audio_penalty=False)
        result = select(cs, k=2, duration=60, gaps=[(0, 10)], objective=obj)
        self.assertEqual([c['id'] for c in result['selected']], ['feasible'])

    def test_marginal_coverage_never_increases_as_set_grows(self):
        cs = [candidate(str(i), i * 45) for i in range(4)]
        vectors = {c['id']: [1, 0] for c in cs}
        obj = OccurrenceObjective(cs, vectors, audio_penalty=False, weighted=True)
        old = obj.gains.copy()
        for c in cs:
            obj.remember(c)
            self.assertTrue(np.all(obj.gains >= -1e-12))
            self.assertTrue(np.all(obj.gains <= old + 1e-12))
            old = obj.gains.copy()
        self.assertTrue(np.allclose(obj.gains, 0))

    def test_invalid_scale_and_times_fail(self):
        cs = [candidate('a', 2)]
        for scale in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                OccurrenceObjective(cs, {'a': [1, 0]}, audio_penalty=False, seconds=scale)
        cs[0]['event_time'] = float('nan')
        with self.assertRaises(ValueError):
            OccurrenceObjective(cs, {'a': [1, 0]}, audio_penalty=False)
