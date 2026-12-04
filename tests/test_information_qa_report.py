import copy
import unittest
from scripts.report_information_qa import analyze, CONDITIONS


class InformationQAReportTests(unittest.TestCase):
    def reports(self):
        base = {'expected': 2, 'status_counts': {'valid': 1, 'missing': 1}, 'rows': [
            {'id': 'a', 'video_id': 'a', 'correct': True, 'status': 'valid'},
            {'id': 'b', 'video_id': 'b', 'correct': False, 'status': 'missing'}]}
        return {name: copy.deepcopy(base) for name in CONDITIONS}

    def test_missing_predictions_stay_in_denominator(self):
        result = analyze(self.reports())
        self.assertEqual(result['denominator'], 2)
        self.assertEqual(result['accuracy']['V-flat'], .5)
        self.assertEqual(len(result['contrasts']), 3)
        self.assertTrue(all(r['holm_p'] == 1 for r in result['contrasts']))

    def test_unmatched_question_is_rejected(self):
        reports = self.reports()
        reports['V-flat']['rows'][1].update(id='c', video_id='c')
        with self.assertRaisesRegex(ValueError, 'paired question membership'):
            analyze(reports)


if __name__ == '__main__':
    unittest.main()
