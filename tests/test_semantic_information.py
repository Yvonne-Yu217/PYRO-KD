import unittest
import numpy as np

from src.selection.information_value import select
from src.selection.semantic_information import SemanticObjective


def candidate(ident, time, importance=3, coverage='none'):
    return {'id': ident, 'event_time': time, 'estimated_seconds': 3,
            'facts': [{'text': 'Observable action ' + ident,
                       'importance': importance, 'coverage': coverage}]}


class SemanticInformationTests(unittest.TestCase):
    def test_coverage_represents_frequent_cluster_not_importance(self):
        cs = [candidate('a', 2, 1), candidate('b', 6, 1), candidate('c', 10, 3)]
        vectors = {'a': [1, 0], 'b': [1, 0], 'c': [0, 1]}
        coverage = SemanticObjective(cs, vectors, kind='coverage', audio_penalty=False)
        novelty = SemanticObjective(cs, vectors, kind='novelty', audio_penalty=False)
        self.assertGreater(coverage.score(cs[0]), coverage.score(cs[2]))
        self.assertGreater(novelty.score(cs[2]), novelty.score(cs[0]))
        coverage.remember(cs[0])
        self.assertAlmostEqual(coverage.score(cs[1]), 0)
        self.assertAlmostEqual(coverage.score(cs[2]), 1 / 3)

    def test_audio_covered_cluster_and_unknown(self):
        cs = [candidate('a', 2, coverage='full'), candidate('b', 6, coverage='unknown')]
        vectors = {'a': [1, 0], 'b': [0, 1]}
        objective = SemanticObjective(cs, vectors, kind='coverage', audio_penalty=True)
        self.assertEqual(objective.score(cs[0]), 0)
        self.assertEqual(objective.score(cs[1]), .5)

    def test_cosine_negative_is_not_an_extra_novelty_bonus(self):
        cs = [candidate('a', 2), candidate('b', 6)]
        objective = SemanticObjective(cs, {'a': [1, 0], 'b': [-1, 0]},
                                      kind='novelty', audio_penalty=False)
        objective.remember(cs[0])
        self.assertEqual(objective.score(cs[0]), 0)
        self.assertEqual(objective.score(cs[1]), 1)

    def test_global_memory_and_scheduler_survive_custom_objective(self):
        cs = [candidate('a', 3), candidate('b', 65), candidate('c', 70)]
        vectors = {'a': [1, 0], 'b': [1, 0], 'c': [0, 1]}
        result = select(cs, k=4, duration=120, gaps=[(0, 10), (60, 80)],
                        mode='hierarchical', objective=SemanticObjective(
                            cs, vectors, kind='coverage', audio_penalty=False))
        self.assertEqual([c['id'] for c in result['selected']], ['a', 'c'])
        self.assertEqual(result['realized_k'], 2)  # zero utility is not padded
        for c in result['selected']:
            self.assertLessEqual(c['scheduled_seconds'], 3)
        self.assertEqual(result['narration_seconds'], 6)

    def test_infeasible_best_candidate_does_not_block_other_choices(self):
        cs = [candidate('a', 2), candidate('b', 20, 2)]
        objective = SemanticObjective(cs, {'a': [1, 0], 'b': [0, 1]},
                                      kind='novelty', audio_penalty=False)
        result = select(cs, k=1, duration=30, gaps=[(19, 25)], objective=objective)
        self.assertEqual(result['selected'][0]['id'], 'b')

    def test_invalid_embeddings_fail_before_selection(self):
        cs = [candidate('a', 2)]
        for vector in ([0, 0], [np.nan, 0], [2, 0]):
            with self.assertRaises(ValueError):
                SemanticObjective(cs, {'a': vector}, kind='coverage', audio_penalty=False)

    def test_custom_score_cannot_silently_override_other_score(self):
        cs = [candidate('a', 2)]
        objective = SemanticObjective(cs, {'a': [1, 0]}, kind='coverage', audio_penalty=False)
        with self.assertRaises(ValueError):
            select(cs, k=1, duration=30, objective=objective, cache_novelty=True)


if __name__ == '__main__':
    unittest.main()
