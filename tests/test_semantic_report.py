import unittest
from scripts.report_semantic_matrix import contrasts, index_complete


class SemanticReportTests(unittest.TestCase):
    def test_three_tied_contrasts_are_retained(self):
        rs = {str(i): {'video_id': str(i), 'correct': bool(i % 2)} for i in range(10)}
        data = {name: rs for name in ('u', 'flat', 'hier')}
        out = contrasts(data, [('flat', 'u'), ('hier', 'u'), ('hier', 'flat')],
                        metric='correct', group_key='video_id', binary=True)
        self.assertEqual(len(out), 3)
        self.assertTrue(all(r['holm_p'] == 1 for r in out))

    def test_missing_condition_rows_cannot_be_reported_complete(self):
        with self.assertRaises(ValueError):
            index_complete([{'id': 'a'}], {'a', 'b'}, 'id')
        with self.assertRaises(ValueError):
            index_complete([{'id': 'a'}, {'id': 'a'}], {'a'}, 'id')

    def test_cluster_identity_cannot_change_between_conditions(self):
        data = {'a': {'q': {'video_id': 'one', 'correct': True}},
                'b': {'q': {'video_id': 'two', 'correct': False}}}
        with self.assertRaises(ValueError):
            contrasts(data, [('a', 'b')], metric='correct', group_key='video_id', binary=True)


if __name__ == '__main__':
    unittest.main()
