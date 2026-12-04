"""Synthetic integration checks. These are not model-quality measurements."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from scripts.run_information_value import facts,do_select,generate,digest,prior_examples


class ScriptedBackend:
    model_id='synthetic-test-only'
    max_side=768
    def __init__(self): self.calls=[]
    def generate(self,requests):
        from src.generation.backends import GenResult
        results=[]
        for request in requests:
            self.calls.append(request.id)
            text='3' if request.id.endswith(':importance') else 'none' if request.id.endswith(':coverage') else 'A plane flies over a car.'
            results.append(GenResult(request.id,text=text,new_tokens=8))
        return results


class PipelineTests(unittest.TestCase):
    def test_audio_qa_uses_audio_but_can_select_without_any_speech_gap(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); image=root/'image.jpg'; image.write_bytes(b'synthetic')
            candidate={'id':'v:00000','video_id':'v','event_time':2.,'frames':[str(image)]*4,
                       'frame_times':[1.,1.5,2.5,3.],'estimated_seconds':3.,
                       'audio_evidence':{'speech':[{'start':0.,'end':5.,'text':'Look over here.'}],'events':[]}}
            prepared={'qa':True,'audio_qa':True,'videos':[{'video_id':'v','duration':5.,'k':1,
                        'gaps':[],'candidates':[candidate],'controls':{}}]}
            (root/'prepared.json').write_text(json.dumps(prepared))
            backend=ScriptedBackend(); args=SimpleNamespace(limit=None,allow_partial=False)
            facts({},root,args,backend)
            self.assertIn('v:00000:coverage',backend.calls)
            do_select(root,args)
            selections=json.loads((root/'selection.json').read_text())
            self.assertEqual({s['condition'] for s in selections},
                {'V-flat','V-hierarchical','AV-flat','AV-hierarchical','AV-no-coverage'})
            self.assertTrue(all(s['realized_k']==1 and s['qa'] and s['narration_seconds']==0 for s in selections))

    def test_facts_selection_and_both_priors_share_grounded_input(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); image=root/'image.jpg';image.write_bytes(b'synthetic-test-image')
            candidate={'id':'video:00000','video_id':'video','event_time':2.,'frames':[str(image)]*4,
                       'frame_times':[1.,1.5,2.5,3.],'estimated_seconds':3.,
                       'audio_evidence':{'streams':{'asr':'ok'},'speech':[{'start':1.,'end':2.,'text':'What was that?'}],'events':[]}}
            prepared={'qa':False,'videos':[{'video_id':'video','duration':30.,'k':2,'gaps':[[0.,30.]],
                                           'candidates':[candidate],'controls':{}}]}
            (root/'prepared.json').write_text(json.dumps(prepared))
            backend=ScriptedBackend()
            args=SimpleNamespace(limit=None,allow_partial=False,prior='P0')
            facts({},root,args,backend)
            saved=json.loads((root/'facts'/(digest(candidate['id'])+'.json')).read_text())
            self.assertEqual(saved['facts'],[{'text':'A plane flies over a car.','importance':3,'coverage':'none'}])
            do_select(root,args)
            selections=json.loads((root/'selection.json').read_text())
            self.assertEqual(len(selections),5)
            self.assertTrue(all(s['realized_k']==1 for s in selections))
            generate({},root,args,backend)
            rows=[json.loads(l) for l in (root/'generations-P0.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),5)
            self.assertEqual(len({r['id'] for r in rows}),5)
            self.assertTrue(all(r['frames']==candidate['frames'] and r['event_time']==2. for r in rows))
            self.assertEqual(backend.calls.count('video:00000:P0'),1)
            exemplars=root/'exemplars.json'
            bundle={'schema':'reframed-train-exemplars-v1','source_sha256':{'train':'synthetic'},
                    'excluded_movie_ids':['eval-movie'],'examples':[
                        {'text':x,'video_id':f'train-{i}','movie_id':f'train-movie-{i}',
                         'split':'train','track':'us','start':0.,'end':1.}
                        for i,x in enumerate(['A person waits.','The door closes.','Rain falls.'])]}
            exemplars.write_text(json.dumps(bundle))
            args.prior='P1'
            generate({'generation':{'exemplars_path':str(exemplars)}},root,args,backend)
            self.assertEqual(backend.calls.count('video:00000:P1'),1)
            bundle['examples'][0]['video_id']='video'
            exemplars.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(ValueError,'evaluated videos'):
                prior_examples({'generation':{'exemplars_path':str(exemplars)}},root,'P1')

    def test_missing_candidate_output_cannot_silently_complete_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'prepared.json').write_text(json.dumps({'qa':False,'videos':[{'candidates':[{'id':'missing'}]}]}))
            with self.assertRaisesRegex(ValueError,'facts incomplete'):
                do_select(root,SimpleNamespace(allow_partial=False))


if __name__=='__main__': unittest.main()
