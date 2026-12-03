import unittest
from scripts.export_information_value_qa import reference_geometry


class QAExportTests(unittest.TestCase):
    def test_preserve_frozen_window_geometry_and_budget(self):
        row={'frames_per_moment':4,'window_seconds':2.,'k_realized':15,'frames':['frame']*60}
        self.assertEqual(reference_geometry(row),(4,2.))
        with self.assertRaisesRegex(ValueError,'frame count'):
            reference_geometry({**row,'frames':['frame']*15})
        with self.assertRaisesRegex(ValueError,'four-frame'):
            reference_geometry({**row,'frames_per_moment':1,'window_seconds':0.})


if __name__=='__main__': unittest.main()
