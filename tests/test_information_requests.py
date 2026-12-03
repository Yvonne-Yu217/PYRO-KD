import tempfile
import unittest
from pathlib import Path
from scripts.run_information_value import request,json_reply,scalar_reply


class FakeBackend:
    model_id='test-only'
    max_side=768
    def __init__(self): self.calls=0
    def generate(self,requests):
        from src.generation.backends import GenResult
        self.calls+=1
        return [GenResult(r.id,text='{"facts":[]}',new_tokens=5) for r in requests]


class RequestTests(unittest.TestCase):
    def test_resume_reuses_exact_request(self):
        with tempfile.TemporaryDirectory() as d:
            backend=FakeBackend()
            a=request(backend,Path(d),'test','prompt')
            b=request(backend,Path(d),'test','prompt')
            self.assertEqual(a,b)
            self.assertEqual(backend.calls,1)

    def test_changed_image_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); image=root/'image.jpg';image.write_bytes(b'first')
            backend=FakeBackend()
            request(backend,root,'test','prompt',[str(image)])
            image.write_bytes(b'changed')
            with self.assertRaises(ValueError): request(backend,root,'test','prompt',[str(image)])
            self.assertEqual(backend.calls,1)

    def test_model_or_prompt_change_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            backend=FakeBackend();root=Path(d)
            request(backend,root,'test','prompt')
            with self.assertRaises(ValueError): request(backend,root,'test','different prompt')
            backend.model_id='different-model'
            with self.assertRaises(ValueError): request(backend,root,'test','prompt')

    def test_corrupt_resume_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            backend=FakeBackend();root=Path(d)
            request(backend,root,'test','prompt')
            next((root/'requests').glob('*.json')).write_text('{partial')
            with self.assertRaises(ValueError): request(backend,root,'test','prompt')

    def test_json_fences_only_no_favorable_substring_parsing(self):
        self.assertEqual(json_reply('```json\n{"coverage":["unknown"]}\n```'),{'coverage':['unknown']})
        with self.assertRaises(ValueError): json_reply('explanation {"coverage":["none"]}')

    def test_scalar_judgments_are_strict(self):
        self.assertEqual(scalar_reply('3.',{'1','2','3'}),'3')
        self.assertEqual(scalar_reply('Unknown',{'unknown'}),'unknown')
        for value in ('probably 3','3 or 2','none but partial'):
            with self.assertRaises(ValueError): scalar_reply(value,{'1','2','3','none','partial'})


if __name__=='__main__': unittest.main()
