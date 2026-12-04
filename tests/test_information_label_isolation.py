import unittest
from unittest.mock import patch
from scripts.run_information_value import candidate_records, uses_audio


class CandidateLabelIsolationTests(unittest.TestCase):
    def test_egoschema_never_opens_the_answer_bearing_adapter(self):
        config = {'dataset': {'name': 'egoschema', 'subset': ['a', 'b'], 'split': 'test'}}
        with patch('src.experiments.data.load_records', side_effect=AssertionError('answer-bearing adapter called')):
            records = candidate_records(config)
        self.assertEqual([r.video_id for r in records], ['a', 'b'])
        self.assertTrue(all(r.qa == [] and r.ad is None and r.transcript is None for r in records))

    def test_membership_must_be_explicit_and_unique(self):
        for value in ('all', ['a', 'a'], [], ['']):
            with self.assertRaisesRegex(ValueError, 'unique frozen video IDs'):
                candidate_records({'dataset': {'name': 'egoschema', 'subset': value}})

    def test_video_mme_never_reads_annotations(self):
        config = {'dataset': {'name': 'video-mme', 'subset': ['808', '802'], 'split': 'test'}}
        with patch('src.experiments.data.load_records', side_effect=AssertionError('annotations read')):
            records = candidate_records(config)
        self.assertEqual([r.video_id for r in records], ['808', '802'])
        self.assertTrue(all(r.dataset == 'video-mme' and not r.qa and r.ad is None for r in records))

    def test_audio_evidence_is_independent_of_playback_constraints(self):
        self.assertTrue(uses_audio({'qa': False}))
        self.assertFalse(uses_audio({'qa': True}))
        self.assertTrue(uses_audio({'qa': True, 'audio_qa': True}))


if __name__ == '__main__':
    unittest.main()
