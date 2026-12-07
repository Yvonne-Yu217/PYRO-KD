import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tests import test_semantic_matrix as fixtures
from scripts.audit_selection_mechanisms import audit, evidence_state, selection_geometry
from scripts.report_semantic_matrix import report
from scripts.run_semantic_matrix import (REPO, REVISION, digest, export_qa,
                                        matrix_select, prepare, sha, verify)


class OccurrenceMatrixTests(unittest.TestCase):
    def test_new_frozen_matrix_export_audit_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, cs = fixtures.SemanticMatrixTests().fixture(base)
            root = base / 'occurrence'
            policy = json.loads((REPO / 'configs/occurrence_matrix.json').read_text())['selection_policy']
            prepare(source, root, policy=policy,
                    additional_sources=[REPO / 'src/selection/occurrence_information.py',
                                        REPO / 'configs/occurrence_matrix.json'])
            (root / 'embeddings').mkdir()
            path = root / 'embeddings/v.npz'
            vectors = np.zeros((3, 384), dtype=np.float32)
            vectors[:, :3] = np.eye(3)
            np.savez_compressed(path, embeddings=vectors)
            path.with_suffix('.json').write_text(json.dumps({
                'ids': [c['id'] for c in cs], 'array_sha256': sha(path),
                'texts_sha256': digest(['A person waves', 'A train arrives', 'Rain falls']),
                'encoder_revision': REVISION, 'freeze_sha256': sha(root / 'input-freeze.json')}))
            matrix_select(root)
            export_qa(root)
            audit(root, root / 'audit')
            manifest = json.loads((root / 'qa-export.json').read_text())
            self.assertEqual(set(manifest['conditions']), {'U-matched'} | {
                f'V-{kind}-{mode}' for kind in policy['objectives']
                for mode in ('flat', 'hierarchical')})
            self.assertFalse(manifest['shortfalls'])
            self.assertEqual(manifest['export_deletions'], 0)
            before = sha(root / 'selection.json')
            matrix_select(root)
            export_qa(root)
            audit(root, root / 'audit')
            self.assertEqual(before, sha(root / 'selection.json'))
            self.assertEqual(verify(root)[0]['selection_policy'], policy)
            evidence = json.loads((root / 'audit/summary.json').read_text())
            self.assertEqual(evidence['evidence_coverage_counts'], [
                {'evidence': 'no_evidence', 'coverage': 'unknown', 'count': 3}])
            # Exercise all seven new conditions through the actual report path.
            config = json.loads((REPO / 'configs/occurrence_matrix.json').read_text())
            config['datasets']['ego-pilot'].update(videos=1, questions=1)
            config_path = base / 'report-config.json'
            config_path.write_text(json.dumps(config))
            (root / 'qa-predictions').mkdir(exist_ok=True)
            (root / 'qa-evaluation').mkdir(exist_ok=True)
            for name in manifest['conditions']:
                pp = root / 'qa-predictions' / (name + '.jsonl')
                pp.write_text(json.dumps({'id': 'q', 'answer': 'A'}) + '\n')
                evaluation = {
                    'input_sha256': sha(pp), 'expected': 1,
                    'status_counts': {'valid': 1}, 'dataset': 'egoschema',
                    'split': 'pilot', 'config_sha256': 'same-test-config',
                    'answers_sha256': 'same-test-answers',
                    'rows': [{'id': 'q', 'video_id': 'v', 'status': 'valid', 'correct': True}]}
                (root / 'qa-evaluation' / (name + '.json')).write_text(json.dumps(evaluation))
            report(root, 'ego-pilot', config_path)
            summary = json.loads((root / 'matrix-report.json').read_text())
            self.assertEqual(len(summary['summary']), 7)
            self.assertEqual(len(summary['paired_contrasts']), 4)
            self.assertTrue(all(p['holm_p'] == 1 for p in summary['paired_contrasts']))

    def test_audio_gate_distinguishes_evidence_from_missing_information(self):
        self.assertEqual(evidence_state({}), 'no_evidence')
        c = {'audio_evidence': {'speech': [{'text': ' [Music] '}], 'events': []}}
        self.assertEqual(evidence_state(c), 'generic_or_empty_only')
        c['audio_evidence']['events'].append({'label': 'Door'})
        self.assertEqual(evidence_state(c), 'events_only')
        c['audio_evidence']['speech'].append({'text': 'Come inside.'})
        self.assertEqual(evidence_state(c), 'speech_and_events')

    def test_equal_semantic_matches_use_nearest_occurrence_for_audit(self):
        cs = [{'id': str(i), 'event_time': t, 'facts': [{'importance': 3}]}
              for i, t in enumerate([0, 120, 121])]
        vectors = {c['id']: [1, 0] for c in cs}
        result = selection_geometry(cs, cs[:2], vectors, 150)
        self.assertEqual(result['best_semantic_match_over_60s'], 0)
        self.assertAlmostEqual(result['mean_nearest_selected_time_seconds'], 1 / 3)
