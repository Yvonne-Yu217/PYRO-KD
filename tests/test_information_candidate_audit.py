import unittest
from scripts.audit_information_qa_candidates import audit


class CandidateAuditTests(unittest.TestCase):
    def test_only_sound_event_class_has_a_label_exception(self):
        data={'qa':True,'videos':[{'candidates':[{'audio_evidence':{'events':[{'label':'Footsteps','time':2}]}}]}]}
        self.assertEqual(audit(data)['audio_event_class_fields'],1)
        data['videos'][0]['candidates'][0]['audio_evidence']['events'][0]['answer']='B'
        with self.assertRaisesRegex(ValueError,'answer-like'):
            audit(data)

    def test_reject_label_elsewhere_and_nested_answer_payload(self):
        for data in ({'label':'B'},{'videos':[{'candidates':[{'label':'B'}]}]},
                     {'videos':[{'candidates':[{'audio_evidence':{'events':[{'label':{'answer':'B'}}]}}]}]}):
            with self.assertRaises(ValueError):
                audit(data)
