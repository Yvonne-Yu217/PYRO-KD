import tempfile
from pathlib import Path
import unittest
from scripts.run_information_value import coverage_label
from tests.test_information_pipeline import ScriptedBackend


class CoverageTests(unittest.TestCase):
    def test_music_only_cannot_reduce_visual_priority(self):
        backend=ScriptedBackend()
        candidate={'id':'video:0','audio_evidence':{'speech':[],
                   'events':[{'time':45.,'label':'Music','superclass':'music'}]}}
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(coverage_label(backend,Path(directory),candidate,
                             'A bloodied person moves a hand to their chest.'),'unknown')
        self.assertEqual(backend.calls,[])

    def test_concrete_sound_retains_a_judgment_request_without_metadata_noise(self):
        backend=ScriptedBackend()
        candidate={'id':'video:0','audio_evidence':{'speech':[],
                   'events':[{'time':2.,'label':'Door','strength':.9}]}}
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(coverage_label(backend,Path(directory),candidate,'A person opens a door.'),'none')
        self.assertEqual(backend.calls,['video:0:coverage'])


if __name__=='__main__':unittest.main()
