#!/usr/bin/env python3
"""Reconstruct frozen matrix statistics from downloaded per-example scores."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_semantic_matrix import contrasts, index_complete


def read(path):
    return json.loads(path.read_text())


def verify(root, datasets):
    cfg = read(Path(__file__).resolve().parents[1] / 'configs/occurrence_matrix.json')
    result = {'scope': 'local per-example score reconstruction; source hash verification recorded separately',
              'datasets': {}}
    for dataset in datasets:
        report = read(root / f'{dataset}-matrix-report.json')
        settings = cfg['datasets'][dataset]
        qa = dataset.startswith('ego-') or dataset == 'video-mme'
        binary = dataset.startswith('ego-')
        expected_names = {f'{modality}-{objective}-{mode}'
                          for modality in (('V',) if binary else ('V', 'AV'))
                          for objective in cfg['selection_policy']['objectives']
                          for mode in ('flat', 'hierarchical')}
        expected_names.add('U-matched' if qa else 'U-shared')
        if not binary:
            expected_names.update(('A_cue-shared', 'AV_v2-shared'))
        assert set(report['conditions']) == expected_names
        if qa:
            rows = {name: read(root / f'{dataset}-qa-evaluation-{name}.json')['rows']
                    for name in report['conditions']}
            key, metric, group = 'id', 'correct', 'video_id'
            for name, values in rows.items():
                assert all(row['correct'] == (row['status'] == 'valid' and
                           row['predicted_index'] == row['answer_index']) for row in values)
                assert sum(row['correct'] for row in values) == report['summary'][name]['correct']
                assert Counter(row['status'] for row in values) == Counter(
                    {k: v for k, v in report['summary'][name]['status_counts'].items() if v})
        else:
            scored = read(root / f'{dataset}-analysis-captions-P0.json')
            rows = {name: [r for r in scored['videos'] if r['condition'] == name]
                    for name in report['conditions']}
            key, metric, group = 'video_id', 'f1', 'group'
        expected = {r[key] for r in next(iter(rows.values()))}
        assert len(expected) == settings['questions' if qa else 'videos']
        indexed = {name: index_complete(values, expected, key) for name, values in rows.items()}
        pairs = cfg['ego_contrasts' if binary else 'ad_and_long_contrasts']
        recomputed = contrasts(indexed, pairs, metric=metric, group_key=group, binary=binary)
        assert len(recomputed) == len(report['paired_contrasts']) == 4
        for actual, recorded in zip(recomputed, report['paired_contrasts']):
            assert set(actual) == set(recorded)
            for key, value in actual.items():
                if isinstance(value, float):
                    assert math.isclose(value, recorded[key], abs_tol=1e-12, rel_tol=0), (dataset, key)
                else:
                    assert value == recorded[key], (dataset, key)
        item = {'conditions': len(rows), 'evaluated_rows': sum(map(len, rows.values())),
                'recomputed_contrasts': 4, 'all_match': True}
        if not qa:
            item['playback'] = {}
            for prior in ('P0', 'P1'):
                scored = read(root / f'{dataset}-analysis-captions-{prior}.json')
                assert scored['summary'] == report['summary'][prior]
                for name in report['conditions']:
                    values = [r for r in scored['videos'] if r['condition'] == name]
                    index_complete(values, expected, 'video_id')
                    summary = next(r for r in scored['summary'] if r['condition'] == name)
                    assert math.isclose(summary['macro_f1'], sum(r['f1'] for r in values) / len(values), abs_tol=1e-12)
                    for row in values:
                        denominator = 2 * row['tp'] + row['fp'] + row['fn']
                        f1 = 2 * row['tp'] / denominator if denominator else 0.0
                        assert math.isclose(row['f1'], f1, abs_tol=1e-12)
                playback = read(root / f'{dataset}-final-{prior}-report.json')['videos']
                for name in report['conditions']:
                    index_complete([r for r in playback if r['condition'] == name], expected, 'video_id')
                assert all(v['planned_k'] == v['realized_k'] + len(v['rejected']) for v in playback)
                item['playback'][prior] = {
                    'planned': sum(v['planned_k'] for v in playback),
                    'realized': sum(v['realized_k'] for v in playback),
                    'rejection_counts': dict(Counter(r['reason'] for v in playback for r in v['rejected'])),
                    'speech_overlap_seconds': sum(v['speech_overlap_seconds_sum']['union'] for v in playback),
                    'max_excess_layer_seconds': max(v['narration_excess_layer_seconds'] for v in playback)}
        result['datasets'][dataset] = item
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('docs/occurrence-results'))
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.datasets)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
