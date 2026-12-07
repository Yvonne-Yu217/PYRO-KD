#!/usr/bin/env python3
"""Hash-check immutable result bindings and prepare bounded score downloads."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def collect(base, destination, datasets):
    destination.mkdir(parents=True, exist_ok=True)
    result = {'source_sha': (base / 'v1-source.sha').read_text().strip(),
              'collector_sha256': sha(Path(__file__)), 'datasets': {}, 'errors': []}
    for dataset in datasets:
        root = base / 'results-v1' / dataset
        report_path = root / 'matrix-report.json'
        if not report_path.exists():
            result['errors'].append(dataset + ': matrix report missing')
            continue
        report = read(report_path)
        bindings = []
        for filename, expected in report['source_sha256'].items():
            p = Path(filename)
            actual = sha(p) if p.exists() else None
            bindings.append({'path': filename, 'expected': expected, 'actual': actual,
                             'matches': actual == expected})
            if actual != expected:
                result['errors'].append('binding mismatch: ' + filename)
        exports = [report_path, root / 'input-freeze.json', root / 'selection-audit.json']
        if dataset.startswith('ego-') or dataset == 'video-mme':
            exports += [root / 'qa-complete.json', root / 'qa-export.json']
            exports += sorted((root / 'qa-evaluation').glob('*.json'))
        else:
            exports += [root / 'analysis' / ('captions-' + prior + '.json') for prior in ('P0', 'P1')]
            exports += [root / ('final-' + prior) / 'report.json' for prior in ('P0', 'P1')]
        reuse_verified = 0
        if dataset in ('ego-heldout', 'video-mme'):
            reuse_path = root / 'embedding-reuse.json'
            if not reuse_path.exists():
                result['errors'].append('embedding reuse manifest missing: ' + dataset)
            else:
                reuse = read(reuse_path)
                assert reuse['new_freeze_sha256'] == sha(root / 'input-freeze.json')
                assert len(reuse['rows']) == report['expected_videos']
                assert len({r['destination'] for r in reuse['rows']}) == len(reuse['rows'])
                for row in reuse['rows']:
                    source, target = Path(row['source']), Path(row['destination'])
                    assert target.parent == root / 'embeddings'
                    assert sha(source) == sha(target) == row['source_array_sha256']
                    assert sha(source.with_suffix('.json')) == row['source_metadata_sha256']
                    assert sha(target.with_suffix('.json')) == row['destination_metadata_sha256']
                    reuse_verified += 1
                exports.append(reuse_path)
        downloads = []
        for source in exports:
            if not source.exists():
                result['errors'].append('export missing: ' + str(source))
                continue
            name = dataset + '-' + str(source.relative_to(root)).replace('/', '-')
            target = destination / (name + '.gz')
            target.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
            if target.stat().st_size > 1048576:
                result['errors'].append('compressed export exceeds transfer cap: ' + str(target))
            downloads.append({'source': str(source), 'source_sha256': sha(source),
                              'path': str(target), 'sha256': sha(target), 'bytes': target.stat().st_size})
        item = {'bindings': bindings, 'downloads': downloads,
                'reused_embedding_arrays_verified': reuse_verified}
        audit_root = root / 'mechanism-audit'
        if (audit_root / 'summary.json').exists():
            audit = read(audit_root / 'summary.json')
            assert audit['selection_sha256'] == sha(root / 'selection.json')
            assert audit['input_freeze_sha256'] == sha(root / 'input-freeze.json')
            grouped, same = defaultdict(list), Counter()
            for entry in audit['videos'].values():
                p = Path(entry['path'])
                assert sha(p) == entry['sha256'], p
                video = read(p)
                for name, geometry in video['conditions'].items():
                    grouped[name].append(geometry)
                same.update(k for k, v in video['identical_v_av'].items() if v)
            geometry = {}
            for name, values in grouped.items():
                nonempty = [v for v in values if v['mean_nearest_selected_time_seconds'] is not None]
                geometry[name] = {
                    'videos': len(values), 'videos_with_selection': len(nonempty),
                    'selected': sum(v['selected'] for v in values),
                    'candidates': sum(v['candidates'] for v in values),
                    'mean_largest_gap_seconds': statistics.mean(v['largest_unrepresented_interval_seconds'] for v in values),
                    'mean_nearest_time_seconds': statistics.mean(v['mean_nearest_selected_time_seconds'] for v in nonempty) if nonempty else None,
                    'best_semantic_match_over_60s': sum(v['best_semantic_match_over_60s'] for v in values),
                    'mean_global_coverage': statistics.mean(v['mean_global_semantic_coverage'] for v in values),
                    'mean_occurrence_coverage': statistics.mean(v['mean_occurrence_coverage_60s'] for v in values),
                    'importance_counts': dict(sum((Counter(v['importance_counts']) for v in values), Counter()))}
            item['mechanism_audit'] = {'scope': audit['scope'], 'summary_sha256': sha(audit_root / 'summary.json'),
                                       'verified_video_files': len(audit['videos']), 'conditions': geometry,
                                       'identical_v_av': dict(same)}
        result['datasets'][dataset] = item
    result['complete'] = not result['errors'] and set(result['datasets']) == set(datasets)
    write(destination / 'collection.json', result)
    print(json.dumps({'complete': result['complete'], 'datasets': list(result['datasets']), 'errors': result['errors']}))
    return result['complete']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', required=True)
    a = p.parse_args()
    raise SystemExit(0 if collect(a.base, a.destination, a.datasets) else 1)
