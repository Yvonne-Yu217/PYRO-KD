#!/usr/bin/env python
"""Fixed-membership, matched-budget long-QA diagnostics clustered by video."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.stats import paired_bootstrap_diff, holm_adjust
from src.evaluation.significance import wilcoxon_signed_rank

CONDITIONS = ('U-matched', 'V-flat', 'V-hierarchical', 'AV-flat',
              'AV-hierarchical', 'A_cue-shared', 'AV_v2-shared')
PAIRS = (('AV-flat', 'V-flat'), ('AV-hierarchical', 'AV-flat'),
         ('AV-flat', 'AV_v2-shared'))


def analyze(reports):
    indexed, grouped = {}, {}
    for name in CONDITIONS:
        report = reports[name]
        rows = report['rows']
        indexed[name] = {r['id']: r for r in rows}
        if len(indexed[name]) != len(rows) or len(rows) != 36 or report['expected'] != 36:
            raise ValueError('all 36 frozen questions must remain in the denominator')
        groups = defaultdict(list)
        for row in rows:
            if type(row['correct']) is not bool or (row['status'] != 'valid' and row['correct']):
                raise ValueError('failed answers must count incorrect')
            groups[row['video_id']].append(row['correct'])
        if len(groups) != 12 or any(len(xs) != 3 for xs in groups.values()):
            raise ValueError('expected three questions per frozen video')
        grouped[name] = {video: sum(xs)/3 for video, xs in groups.items()}
    ids = set(indexed['U-matched'])
    if any(set(rs) != ids for rs in indexed.values()):
        raise ValueError('different question membership')
    if any(len({indexed[name][ident]['video_id'] for name in CONDITIONS}) != 1 for ident in ids):
        raise ValueError('question/video mapping changed')
    videos = sorted(grouped['U-matched'])
    contrasts = []
    for a, b in PAIRS:
        x, y = [[grouped[name][v] for v in videos] for name in (a, b)]
        row = {'a': a, 'b': b, **paired_bootstrap_diff(x, y), **wilcoxon_signed_rank(x, y)}
        if row['p_value'] is None:
            row['p_value'] = 1.
        contrasts.append(row)
    for row, adjusted in zip(contrasts, holm_adjust([r['p_value'] for r in contrasts])):
        row['holm_p'] = adjusted
    return {'scope': 'descriptive twelve-video Video-MME subset; exploratory',
            'denominator': 36, 'clusters': 12, 'resampling_unit': 'video',
            'resamples': 10000, 'seed': 0, 'contrasts': contrasts,
            'accuracy': {name: sum(r['correct'] for r in rs.values())/36 for name, rs in indexed.items()},
            'by_video': grouped,
            'status_counts': {name: reports[name]['status_counts'] for name in CONDITIONS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    reports, inputs, sources = {}, {}, {}
    for name in CONDITIONS:
        rp = args.root/'qa-evaluation'/(name+'.json')
        pp = args.root/'qa-predictions'/(name+'.jsonl')
        ip = args.root/'qa-inputs'/(name+'.jsonl')
        reports[name] = json.loads(rp.read_text())
        if reports[name]['input_sha256'] != hashlib.sha256(pp.read_bytes()).hexdigest():
            raise ValueError('evaluation/prediction binding mismatch')
        predictions = [json.loads(l) for l in pp.read_text().splitlines()]
        if any(r['selector'] != name or r['audio_context'] != 'none' for r in predictions):
            raise ValueError('wrong selector or answering audio context')
        rows = [json.loads(l) for l in ip.read_text().splitlines()]
        inputs[name] = {r['id']: r for r in rows}
        if len(rows) != len(inputs[name]) or set(inputs[name]) != {r['id'] for r in reports[name]['rows']}:
            raise ValueError('input/evaluation membership mismatch')
        sources[name] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (rp, pp, ip)}
    result = analyze(reports)
    for field in ('membership_sha256', 'subset_sha256', 'annotations_sha256'):
        if len({r[field] for r in reports.values()}) != 1:
            raise ValueError('different frozen evaluation sources')
    budgets = {}
    for ident, reference in inputs['U-matched'].items():
        values = {(inputs[name][ident]['k_realized'], len(inputs[name][ident]['frames'])) for name in CONDITIONS}
        if len(values) != 1:
            raise ValueError('unmatched visual budget')
        k, frames = values.pop()
        if k <= 0 or frames != 4*k:
            raise ValueError('invalid four-frame budget')
        video = reference['video_id']
        if video in budgets and budgets[video] != k:
            raise ValueError('question-conditioned budget')
        budgets[video] = k
    result.update(source_sha256=sources, realized_k_by_video=budgets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
