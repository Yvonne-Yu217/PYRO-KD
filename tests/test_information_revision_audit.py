import json
from pathlib import Path
import tempfile
import unittest

from scripts.compare_information_revisions import compare


class RevisionAuditTests(unittest.TestCase):
    def fixture(self, root, coverage):
        root.mkdir(); (root / 'facts').mkdir()
        candidate = {'id': 'v:0', 'video_id': 'v', 'event_time': 1,
                     'facts': [{'text': 'A person turns.', 'importance': 3, 'coverage': coverage}]}
        prepared = {'videos': [{'video_id': 'v', 'candidates': [{'id': 'v:0'}]}]}
        (root / 'prepared.json').write_text(json.dumps(prepared))
        (root / 'facts' / 'f.json').write_text(json.dumps(candidate))
        selection = [{'condition': 'V-flat', 'video_id': 'v', 'selected': [candidate]}]
        (root / 'selection.json').write_text(json.dumps(selection))
        for prior in ('P0', 'P1'):
            row = {**candidate, 'id': 'v:0:V-flat:' + prior, 'condition': 'V-flat',
                   'prior': prior, 'output': 'A person turns.', 'time': 1}
            (root / f'generations-{prior}.jsonl').write_text(json.dumps(row) + '\n')

    def test_coverage_changes_are_allowed_but_visual_drift_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            self.fixture(a, 'partial'); self.fixture(b, 'unknown')
            report = compare(a, b)
            self.assertTrue(report['passed'])
            self.assertEqual(report['coverage_transitions'],
                             [{'before': 'partial', 'after': 'unknown', 'count': 1}])
            path = b / 'facts' / 'f.json'
            row = json.loads(path.read_text()); row['facts'][0]['importance'] = 2
            path.write_text(json.dumps(row))
            self.assertFalse(compare(a, b)['passed'])

    def test_playback_or_generation_drift_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            self.fixture(a, 'partial'); self.fixture(b, 'unknown')
            path = b / 'generations-P0.jsonl'
            row = json.loads(path.read_text()); row['time'] = 3
            path.write_text(json.dumps(row) + '\n')
            self.assertFalse(compare(a, b)['passed'])


if __name__ == '__main__':
    unittest.main()
