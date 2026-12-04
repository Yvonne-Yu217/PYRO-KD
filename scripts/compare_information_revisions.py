#!/usr/bin/env python
"""Audit a coverage-only revision before interpreting its development effect."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def without_coverage(value):
    if isinstance(value, dict):
        return {k: without_coverage(v) for k, v in value.items()
                if k not in ('coverage', 'coverage_version')}
    if isinstance(value, list):
        return [without_coverage(v) for v in value]
    return value


def indexed(rows, keys):
    result = {tuple(row[k] for k in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate comparison identity')
    return result


def compare(before, after):
    def read(root, name):
        return json.loads((root / name).read_text())
    prepared = read(before, 'prepared.json')
    if prepared != read(after, 'prepared.json'):
        raise ValueError('prepared inputs differ')
    expected = {c['id'] for v in prepared['videos'] for c in v['candidates']}
    facts = [indexed([json.loads(p.read_text()) for p in (root / 'facts').glob('*.json')], ['id'])
             for root in (before, after)]
    if any({k[0] for k in fs} != expected for fs in facts):
        raise ValueError('candidate coverage mismatch')
    changed_noncoverage = []
    transitions = Counter()
    for key, left in facts[0].items():
        right = facts[1][key]
        if without_coverage(left) != without_coverage(right):
            changed_noncoverage.append(key[0])
        for a, b in zip(left.get('facts', []), right.get('facts', [])):
            transitions[(a.get('coverage', 'missing'), b.get('coverage', 'missing'))] += 1
    selections = [indexed(read(root, 'selection.json'), ['condition', 'video_id'])
                  for root in (before, after)]
    if set(selections[0]) != set(selections[1]):
        raise ValueError('selection condition/video coverage mismatch')
    controls = []
    for key, left in selections[0].items():
        if key[0].startswith('V-') or key[0] == 'AV-no-coverage' or key[0].endswith('-shared'):
            controls.append({'condition': key[0], 'video_id': key[1],
                             'unchanged': without_coverage(left) == without_coverage(selections[1][key])})
    generation_controls = []
    for prior in ('P0', 'P1'):
        rows = [indexed([json.loads(line) for line in (root / f'generations-{prior}.jsonl').read_text().splitlines()], ['id'])
                for root in (before, after)]
        for item in controls:
            def relevant(rs):
                return {key: without_coverage(row) for key, row in rs.items()
                        if row['condition'] == item['condition'] and row['video_id'] == item['video_id']}
            generation_controls.append({**item, 'prior': prior,
                                        'unchanged': relevant(rows[0]) == relevant(rows[1])})
    return {'scope': 'Coverage-only development intervention audit; no quality inference',
            'passed': not changed_noncoverage and all(r['unchanged'] for r in controls + generation_controls),
            'prepared_sha256': hashlib.sha256((before / 'prepared.json').read_bytes()).hexdigest(),
            'candidates': len(expected), 'changed_noncoverage_candidates': changed_noncoverage,
            'coverage_transitions': [{'before': a, 'after': b, 'count': n}
                                     for (a, b), n in sorted(transitions.items())],
            'selection_controls': controls, 'generation_controls': generation_controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', required=True, type=Path)
    parser.add_argument('--after', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.before, args.after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'candidates': report['candidates'],
                      'coverage_transitions': report['coverage_transitions']}))
    if not report['passed']:
        raise SystemExit('Coverage-only intervention changed controls; inspect the audit before comparison.')


if __name__ == '__main__':
    main()
