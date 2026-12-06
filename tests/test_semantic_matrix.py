import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts.run_semantic_matrix import (prepare, matrix_select, export_qa, verify,
                                        digest, sha, REVISION, validate_source_labels)


class SemanticMatrixTests(unittest.TestCase):
    def test_audio_tag_labels_are_not_qa_answers(self):
        event = {'time': 2, 'label': 'Door'}
        data = {'videos': [{'candidates': [{'audio_evidence': {'events': [event]}}]}]}
        validate_source_labels(data)
        self.assertEqual(event['label'], 'Door')
        event['answer'] = 'A'
        with self.assertRaises(ValueError): validate_source_labels(data)
        del event['answer']
        data['videos'][0]['label'] = 'A'
        with self.assertRaises(ValueError): validate_source_labels(data)

    def fixture(self, base):
        source = base / 'source'
        (source / 'facts').mkdir(parents=True)
        (source / 'qa-inputs').mkdir()
        cs = []
        for i in range(3):
            t = 4 * i + 2
            c = {'id': f'v:{i}', 'video_id': 'v', 'event_time': t,
                 'frames': [f'frame-{i}-{j}.jpg' for j in range(4)],
                 'frame_times': [t - 1 + j * .5 for j in range(4)],
                 'estimated_seconds': 3}
            cs.append(c)
            f = {**c, 'input_hash': digest(c), 'facts': [
                {'text': ['A person waves', 'A train arrives', 'Rain falls'][i],
                 'importance': 3, 'coverage': 'unknown'}]}
            (source / 'facts' / (digest(c['id']) + '.json')).write_text(json.dumps(f))
        data = {'qa': True, 'videos': [{'video_id': 'v', 'duration': 15,
                'k': 3, 'gaps': [], 'controls': {}, 'candidates': cs}]}
        (source / 'prepared.json').write_text(json.dumps(data))
        (source / 'selection.json').write_text('[]')
        q = {'id': 'q', 'video_id': 'v', 'dataset': 'egoschema', 'split': 'pilot',
             'question': 'What happens?', 'options': ['A person waves', 'A bird flies', 'Snow falls', 'A dog runs'],
             'frames': cs[0]['frames'] + cs[1]['frames'],
             'frame_times': cs[0]['frame_times'] + cs[1]['frame_times'],
             'selected_times': [2, 6], 'k_realized': 2, 'k_requested': 3,
             'selector': 'U-matched', 'audio_context': 'none', 'source_sha256': {}}
        (source / 'qa-inputs/U-matched.jsonl').write_text(json.dumps(q) + '\n')
        return source, cs

    def test_full_visual_matrix_keeps_common_k_before_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, cs = self.fixture(base)
            root = base / 'new'
            prepare(source, root)
            (root / 'embeddings').mkdir()
            path = root / 'embeddings/v.npz'
            vectors = np.zeros((3, 384), dtype=np.float32)
            vectors[:3, :3] = np.eye(3)
            np.savez_compressed(path, embeddings=vectors)
            path.with_suffix('.json').write_text(json.dumps({
                'ids': [c['id'] for c in cs], 'array_sha256': sha(path),
                'texts_sha256': digest(['A person waves', 'A train arrives', 'Rain falls']),
                'encoder_revision': REVISION, 'freeze_sha256': sha(root / 'input-freeze.json')}))
            matrix_select(root)
            export_qa(root)
            audit = json.loads((root / 'qa-export.json').read_text())
            self.assertEqual(len(audit['conditions']), 7)
            self.assertEqual(audit['shortfalls'], [])
            self.assertEqual(audit['export_deletions'], 0)
            for path in (root / 'qa-inputs').glob('*.jsonl'):
                r = json.loads(path.read_text())
                self.assertEqual(r['k_realized'], 2)
                self.assertEqual(len(r['frames']), 8)
            # The original requests and frozen K=3 input remain unchanged.
            self.assertEqual(json.loads((source / 'prepared.json').read_text())['videos'][0]['k'], 3)
            matrix_select(root)  # deterministic resume
            export_qa(root)

    def test_freeze_rejects_mutated_fact(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, _ = self.fixture(base)
            root = base / 'new'
            prepare(source, root)
            next((source / 'facts').glob('*.json')).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed frozen input'):
                verify(root)


if __name__ == '__main__':
    unittest.main()
