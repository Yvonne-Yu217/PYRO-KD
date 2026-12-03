"""Evaluation must retain real speech collisions and reject changed sources."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.finalize_information_value_tts import speech_sources
from src.evaluation.speech_overlap import evaluate_intervals


class SpeechSourcesTests(unittest.TestCase):
    def test_whisper_collision_outside_vad_is_retained_and_staleness_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'video';cache.mkdir()
            audio=cache/'audio.wav';audio.write_bytes(b'fixed audio')
            vad={'speech':[[0.,1.]],'config_hash':'fixed'}
            speech={'complete':True,'provenance':{'audio_sha256':hashlib.sha256(audio.read_bytes()).hexdigest(),
                    'vad_config_hash':'fixed','speech':vad['speech']},'words':[{'start':2.,'end':3.}]}
            for name,value in [('manifest.json',{}),('audio_features.json',vad),('speech_features.json',speech)]:
                (cache/name).write_text(json.dumps(value))
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.glob('*.json')}
            prepared={'config':{'paths':{'cache_root':str(root)}},
                      'videos':[{'video_id':'video','speech':vad['speech'],'cache_hashes':hashes}]}
            with patch('scripts.finalize_information_value_tts.load_manifest',return_value={}), \
                 patch('scripts.finalize_information_value_tts.cache_is_current',return_value=True), \
                 patch('scripts.finalize_information_value_tts.load_current_features',return_value=(vad,None)), \
                 patch('scripts.finalize_information_value_tts.resolve_audio_path',return_value=audio):
                source=speech_sources(prepared)['video']
                metrics=evaluate_intervals([{'id':'caption','start':2.,'duration':1.}],vad['speech'],source['words'],5.)
                self.assertEqual(metrics['speech_overlap_seconds_sum']['vad'],0.)
                self.assertEqual(metrics['speech_overlap_seconds_sum']['union'],1.)
                (cache/'speech_features.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'changed since preparation'):
                    speech_sources(prepared)


if __name__=='__main__': unittest.main()
