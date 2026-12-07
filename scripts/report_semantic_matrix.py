#!/usr/bin/env python3
"""Require complete matrix membership and bind paired analyses to scored files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_semantic_matrix import REPO, read, sha, write_bound, verify, uses_audio
from scripts.prepare_information_fixed_budget import rows
from src.evaluation.stats import paired_bootstrap_diff, holm_adjust
from src.evaluation.significance import wilcoxon_signed_rank, mcnemar_exact


def contrasts(indexed, pairs, *, metric, group_key, binary=False):
    reference = next(iter(indexed.values()))
    ids = sorted(reference)
    if any(set(rs) != set(ids) for rs in indexed.values()):
        raise ValueError('paired membership differs')
    result = []
    for a, b in pairs:
        groups = defaultdict(list)
        for ident in ids:
            left, right = indexed[a][ident], indexed[b][ident]
            if left[group_key] != right[group_key]:
                raise ValueError('paired cluster identity differs')
            groups[left[group_key]].append((left[metric], right[metric]))
        ordered = sorted(groups)
        x = [sum(t[0] for t in groups[g]) / len(groups[g]) for g in ordered]
        y = [sum(t[1] for t in groups[g]) / len(groups[g]) for g in ordered]
        if binary and any(len(xs) != 1 for xs in groups.values()):
            raise ValueError('McNemar diagnostic expects one question per video')
        test = mcnemar_exact(x, y) if binary else wilcoxon_signed_rank(x, y)
        if test['p_value'] is None: test['p_value'] = 1.0
        result.append({'a': a, 'b': b, 'clusters': len(groups), 'metric': metric,
                       'resampling_unit': group_key, **paired_bootstrap_diff(x, y), **test})
    for r, p in zip(result, holm_adjust([r['p_value'] for r in result])):
        r['holm_p'] = p
    return result


def index_complete(rs, expected, key):
    indexed = {r[key]: r for r in rs}
    if len(indexed) != len(rs) or set(indexed) != set(expected):
        raise ValueError('missing, extra or duplicate evaluation rows')
    return indexed


def report(root, dataset, config=None):
    config = Path(config or REPO / 'configs/semantic_matrix.json')
    cfg = read(config)
    settings = cfg['datasets'][dataset]
    freeze, data = verify(root)
    if freeze.get('selection_policy') != cfg.get('selection_policy'):
        raise ValueError('selection policy differs from the frozen experiment')
    videos = {v['video_id'] for v in data['videos']}
    if len(videos) != settings['videos']:
        raise ValueError('wrong frozen video count')
    audio = uses_audio(data)
    names = [f'{modality}-{kind}-{mode}' for modality in (('V', 'AV') if audio else ('V',))
             for kind in cfg.get('selection_policy', {}).get('objectives', ['lexical', 'novelty', 'coverage'])
             for mode in ('flat', 'hierarchical')]
    names += ['U-matched' if data['qa'] else 'U-shared']
    if audio: names += ['A_cue-shared', 'AV_v2-shared']
    bindings = {str(root / 'input-freeze.json'): sha(root / 'input-freeze.json'),
                str(root / 'selection.json'): sha(root / 'selection.json'),
                str(config): sha(config)}
    result = {'dataset': dataset, 'status': 'complete matrix evaluated',
              'scope': 'exploratory repeated evaluation; all declared conditions retained',
              'conditions': names, 'expected_videos': len(videos), 'human_ratings': 'not supplied'}
    if data['qa']:
        manifest = read(root / 'qa-export.json')
        if set(manifest['conditions']) != set(names):
            raise ValueError('QA matrix differs from the declared complete matrix')
        indexed, summaries, evaluations = {}, {}, {}
        expected = {r['id'] for r in rows(root / 'qa-inputs/U-matched.jsonl')}
        if len(expected) != settings['questions']:
            raise ValueError('wrong question count')
        for name in names:
            ip = root / 'qa-inputs' / (name + '.jsonl')
            pp = root / 'qa-predictions' / (name + '.jsonl')
            ep = root / 'qa-evaluation' / (name + '.json')
            evaluation = read(ep)
            if evaluation['input_sha256'] != sha(pp) or sha(ip) != manifest['input_sha256'][name]:
                raise ValueError('stale inference or evaluation binding')
            inp = index_complete(rows(ip), expected, 'id')
            if any(r['selector'] != name for r in inp.values()):
                raise ValueError('wrong input selector identity')
            evaluations[name] = evaluation
            indexed[name] = index_complete(evaluation['rows'], expected, 'id')
            if evaluation['expected'] != len(expected):
                raise ValueError('denominator changed')
            for ident, row in indexed[name].items():
                if row['video_id'] != inp[ident]['video_id']:
                    raise ValueError('question/video binding differs')
                if type(row['correct']) is not bool or (row['status'] != 'valid' and row['correct']):
                    raise ValueError('failed answer counted correct')
            summaries[name] = {'correct': sum(r['correct'] for r in indexed[name].values()),
                               'expected': len(expected), 'status_counts': evaluation['status_counts']}
            bindings.update({str(p): sha(p) for p in (ip, pp, ep)})
        fields = ('membership_sha256', 'subset_sha256', 'annotations_sha256') if audio else (
            'dataset', 'split', 'config_sha256', 'answers_sha256')
        for field in fields:
            if len({r[field] for r in evaluations.values()}) != 1:
                raise ValueError('evaluation protocol differs: ' + field)
        pairs = cfg['ad_and_long_contrasts' if audio else 'ego_contrasts']
        result.update(summary=summaries, shortfalls=manifest['shortfalls'],
                      paired_contrasts=contrasts(indexed, pairs, metric='correct',
                                                 group_key='video_id', binary=not audio))
    else:
        all_priors = {}
        for prior in ('P0', 'P1'):
            ep = root / 'analysis' / f'captions-{prior}.json'
            final = root / f'final-{prior}' / 'final.jsonl'
            evaluation = read(ep)
            if evaluation['input_sha256'] != sha(final):
                raise ValueError('stale AD evaluation')
            rs = evaluation['videos']
            if {r['condition'] for r in rs} != set(names):
                raise ValueError('missing AD conditions')
            indexed = {name: index_complete([r for r in rs if r['condition'] == name], videos, 'video_id')
                       for name in names}
            all_priors[prior] = evaluation['summary']
            if prior == 'P0':
                result['paired_contrasts'] = contrasts(indexed, cfg['ad_and_long_contrasts'],
                                                       metric='f1', group_key='group')
            bindings.update({str(p): sha(p) for p in (ep, final)})
        result['summary'] = all_priors
    result['source_sha256'] = bindings
    write_bound(root / 'matrix-report.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--config', type=Path, default=REPO / 'configs/semantic_matrix.json')
    args = parser.parse_args()
    report(args.root, args.dataset, args.config)


if __name__ == '__main__':
    main()
