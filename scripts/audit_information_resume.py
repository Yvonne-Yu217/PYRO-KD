#!/usr/bin/env python3
"""Verify completed long-video fact caches before an orchestration-only resume."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    args = parser.parse_args()
    base = args.base
    root = base / 'long-qa-v7'
    freeze = json.loads((base / 'freeze-long-v7.json').read_text())
    for directory, key in [('code-long-v7', 'model_git_sha'),
                           ('analysis-long-v8', 'qa_export_report_git_sha')]:
        actual = subprocess.check_output(
            ['git', '-C', str(base / directory), 'rev-parse', 'HEAD'], text=True).strip()
        assert actual == freeze[key], directory
    for path, expected in freeze['input_sha256'].items():
        assert sha(Path(path)) == expected, path
    prepared = json.loads((root / 'prepared.json').read_text())
    assert prepared['qa'] and prepared['audio_qa'] and len(prepared['videos']) == 12
    membership = set()
    bindings = {}
    errors = Counter()
    for video in prepared['videos']:
        for candidate in video['candidates']:
            name = digest(candidate['id']) + '.json'
            assert name not in membership, candidate['id']
            membership.add(name)
            path = root / 'facts' / name
            row = json.loads(path.read_text())
            assert row['input_hash'] == digest(candidate), name
            assert all(row[k] == value for k, value in candidate.items()), name
            bindings[name] = sha(path)
            errors[row.get('error', 'valid')] += 1
    assert membership == {p.name for p in (root / 'facts').glob('*.json')}
    assert len(membership) == 6951
    result = {
        'checked_utc': datetime.now(timezone.utc).isoformat(),
        'freeze_sha256': sha(base / 'freeze-long-v7.json'),
        'prepared_sha256': sha(root / 'prepared.json'),
        'fact_count': len(membership), 'outcome_counts': dict(errors),
        'fact_file_sha256_map_digest': digest(bindings),
        'checks': 'Exact membership, frozen inputs, source commits, per-candidate inputs and all file hashes',
        'original_job': '56138', 'original_state': 'CANCELLED by 0',
        'resume_scope': 'Reuse all facts including failures; frozen CPU selection/export then frozen GPU QA',
    }
    path = root / 'resume-facts-audit.json'
    # The audit is immutable once written; an identical cache may be rechecked.
    if path.exists():
        old = json.loads(path.read_text())
        assert {k:v for k,v in old.items() if k != 'checked_utc'} == {
            k:v for k,v in result.items() if k != 'checked_utc'}
    else:
        path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
