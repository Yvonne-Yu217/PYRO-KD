#!/usr/bin/env python
"""Verify downloaded QA scoring, paired statistics and generation sidecars."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.qa import score_qa


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_scores(report, rescored, domains=None):
    """Check scorer fields exactly, plus frozen Video-MME domain annotations."""
    for key, value in rescored.items():
        if key != 'rows':
            assert report[key] == value, key
    expected = []
    for row in rescored['rows']:
        expected.append({**row, 'domain':domains[row['video_id']]} if domains is not None else row)
    assert report['rows'] == expected, 'scored rows or frozen domain metadata differ'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--recomputed', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    original = json.loads((args.root / 'qa-paired.json').read_text())
    recomputed = json.loads(args.recomputed.read_text())
    assert {k: v for k, v in original.items() if k != 'source_sha256'} == {
        k: v for k, v in recomputed.items() if k != 'source_sha256'}
    conditions = {}
    for name, sources in original['source_sha256'].items():
        assert sorted(sources.values()) == sorted(recomputed['source_sha256'][name].values())
        pp = args.root / 'qa-predictions' / (name + '.jsonl')
        rp = args.root / 'qa-evaluation' / (name + '.json')
        predictions = [json.loads(s) for s in pp.read_text().splitlines()]
        report = json.loads(rp.read_text())
        options = {r['num_options'] for r in predictions}
        assert len(options) == 1
        rescored = score_qa(predictions, {r['id']: r['answer_index'] for r in report['rows']}, options.pop())
        domains = None
        if {r.get('dataset') for r in predictions} == {'video-mme'}:
            subset_path = Path(__file__).resolve().parents[1]/'configs/video_mme_long_subset.json'
            assert sha(subset_path) == report['subset_sha256']
            subset = json.loads(subset_path.read_text())
            domains = {v['video_id']:v['domain'] for v in subset['videos']}
        verify_scores(report, rescored, domains)
        sidecar = pp.with_suffix('.jsonl.provenance.json')
        provenance = json.loads(sidecar.read_text())
        assert {r['run_fingerprint'] for r in predictions} == {provenance['run_fingerprint']}
        attempts_path = pp.with_suffix('.jsonl.attempts.jsonl')
        attempts = [json.loads(s) for s in attempts_path.read_text().splitlines()]
        assert all(r['provenance']['run_fingerprint'] == provenance['run_fingerprint'] for r in attempts)
        timed = [r for r in predictions if r.get('batch_latency_s') is not None]
        assert all(r['batch_size'] == 1 for r in timed)
        conditions[name] = {
            'correct': report['correct'], 'expected': report['expected'],
            'status_counts': report['status_counts'], 'recorded_attempts': len(attempts),
            'measured_generation_seconds': sum(r['batch_latency_s'] for r in timed) if timed else None,
            'generation_latency_records': len(timed),
            'model_load_seconds': sum(r['load_seconds'] for r in attempts),
            'peak_gpu_memory_bytes': max(r['peak_gpu_memory_bytes'] for r in attempts),
            'sidecar_sha256': sha(sidecar), 'attempts_sha256': sha(attempts_path)}
    result = {'scope': 'Downloaded outputs rescored against recorded evaluation labels; paired statistics and source hashes reproduced exactly',
              'paired_report_sha256': sha(args.root / 'qa-paired.json'),
              'verifier_sha256': sha(Path(__file__)), 'conditions': conditions}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
