#!/usr/bin/env python
"""Frozen paired EgoSchema diagnostics, bound to actual predictions and budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.stats import paired_bootstrap_diff, holm_adjust
from src.evaluation.significance import mcnemar_exact

CONDITIONS = ('U-matched', 'V-flat', 'V-hierarchical')
PAIRS = (('V-flat', 'U-matched'), ('V-hierarchical', 'U-matched'),
         ('V-hierarchical', 'V-flat'))


def analyze(reports):
    indexed = {}
    for name in CONDITIONS:
        report = reports[name]
        rows = report['rows']
        by_id = {r['id']: r for r in rows}
        if len(by_id) != len(rows) or len(rows) != report['expected']:
            raise ValueError('duplicate or incomplete evaluation membership')
        if len({r['video_id'] for r in rows}) != len(rows):
            raise ValueError('EgoSchema requires one question per video')
        if any(type(r['correct']) is not bool or (r['status'] != 'valid' and r['correct']) for r in rows):
            raise ValueError('invalid or missing answers must count incorrect')
        indexed[name] = by_id
    ids = sorted(indexed[CONDITIONS[0]])
    if any(set(indexed[name]) != set(ids) for name in CONDITIONS):
        raise ValueError('paired question membership mismatch')
    if any(len({indexed[name][ident]['video_id'] for name in CONDITIONS}) != 1 for ident in ids):
        raise ValueError('paired video identity mismatch')
    contrasts = []
    for a, b in PAIRS:
        x = [indexed[a][ident]['correct'] for ident in ids]
        y = [indexed[b][ident]['correct'] for ident in ids]
        contrasts.append({'a': a, 'b': b, **paired_bootstrap_diff(x, y),
                          **mcnemar_exact(x, y)})
    for row, adjusted in zip(contrasts, holm_adjust([r['p_value'] for r in contrasts])):
        row['holm_p'] = adjusted
    return {'scope': 'separate three-contrast EgoSchema diagnostic family',
            'denominator': len(ids), 'resampling_unit': 'video (one question each)',
            'resamples': 10000, 'seed': 0, 'contrasts': contrasts,
            'accuracy': {name: sum(r['correct'] for r in indexed[name].values()) / len(ids)
                         for name in CONDITIONS},
            'status_counts': {name: reports[name]['status_counts'] for name in CONDITIONS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('preserve prior report identity')
    reports, inputs, sources = {}, {}, {}
    for name in CONDITIONS:
        rp = args.root / 'qa-evaluation' / (name + '.json')
        pp = args.root / 'qa-predictions' / (name + '.jsonl')
        ip = args.root / 'qa-inputs' / (name + '.jsonl')
        report = json.loads(rp.read_text())
        if report['input_sha256'] != hashlib.sha256(pp.read_bytes()).hexdigest():
            raise ValueError('evaluation/prediction binding mismatch')
        predictions = [json.loads(l) for l in pp.read_text().splitlines()]
        if any(r['selector'] != name for r in predictions):
            raise ValueError('condition identity mismatch')
        rows = [json.loads(l) for l in ip.read_text().splitlines()]
        inputs[name] = {r['id']: r for r in rows}
        if len(inputs[name]) != len(rows) or set(inputs[name]) != {r['id'] for r in report['rows']}:
            raise ValueError('input/evaluation membership mismatch')
        reports[name] = report
        sources[name] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp, pp, ip)}
    for field in ('dataset', 'split', 'config_sha256', 'answers_sha256'):
        if len({r[field] for r in reports.values()}) != 1:
            raise ValueError('different evaluation protocol: ' + field)
    if reports['U-matched']['dataset'] != 'egoschema':
        raise ValueError('this report is only for EgoSchema')
    budgets = []
    for ident in inputs['U-matched']:
        values = {(inputs[name][ident]['k_realized'], len(inputs[name][ident]['frames'])) for name in CONDITIONS}
        if len(values) != 1:
            raise ValueError('unmatched visual budget')
        k, frames = values.pop()
        if k <= 0 or frames != 4 * k:
            raise ValueError('invalid four-frame budget')
        budgets.append(k)
    result = analyze(reports)
    result.update(split=reports['U-matched']['split'], source_sha256=sources,
                  budget={'min_k': min(budgets), 'max_k': max(budgets), 'total_frames_per_condition': 4 * sum(budgets)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
