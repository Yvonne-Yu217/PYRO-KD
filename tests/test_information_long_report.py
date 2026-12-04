import copy
import unittest
from scripts.report_information_long_qa import analyze, CONDITIONS


class LongReportTests(unittest.TestCase):
    def fixture(self):
        rows=[{'id':f'{v}-{q}', 'video_id':str(v), 'status':'valid', 'correct':True}
              for v in range(12) for q in range(3)]
        return {name: {'rows':copy.deepcopy(rows), 'expected':36, 'status_counts':{'valid':36}}
                for name in CONDITIONS}

    def test_cluster_by_video_and_retain_missing_answers(self):
        reports=self.fixture()
        reports['AV-flat']['rows'][0].update(status='missing', correct=False)
        reports['AV-flat']['status_counts']={'valid':35,'missing':1}
        result=analyze(reports)
        self.assertEqual(result['clusters'],12)
        self.assertEqual(result['accuracy']['AV-flat'],35/36)
        self.assertEqual(result['by_video']['AV-flat']['0'],2/3)
        self.assertEqual(result['contrasts'][0]['n'],12)

    def test_reject_mismatched_video_mapping(self):
        reports=self.fixture()
        a,b=reports['V-flat']['rows'][0],reports['V-flat']['rows'][3]
        a['video_id'],b['video_id']=b['video_id'],a['video_id']
        with self.assertRaisesRegex(ValueError,'mapping'):
            analyze(reports)
