import unittest
from scripts.export_information_value_qa import reference_geometry, frozen_question_provenance


class QAExportTests(unittest.TestCase):
    def test_long_question_membership_survives_new_frame_export(self):
        source={k:str(i)*64 for i,k in enumerate(('question_membership','subset','annotations'))}
        row={'dataset':'video-mme','source_sha256':source}
        self.assertEqual(frozen_question_provenance(row),source)
        with self.assertRaisesRegex(ValueError,'provenance'):
            frozen_question_provenance({'dataset':'video-mme','source_sha256':{'subset':'unbound'}})
        self.assertEqual(frozen_question_provenance({'dataset':'egoschema'}),{})

    def test_preserve_frozen_window_geometry_and_budget(self):
        row={'frames_per_moment':4,'window_seconds':2.,'k_realized':15,'frames':['frame']*60}
        self.assertEqual(reference_geometry(row),(4,2.))
        with self.assertRaisesRegex(ValueError,'frame count'):
            reference_geometry({**row,'frames':['frame']*15})
        with self.assertRaisesRegex(ValueError,'four-frame'):
            reference_geometry({**row,'frames_per_moment':1,'window_seconds':0.})


if __name__=='__main__': unittest.main()
