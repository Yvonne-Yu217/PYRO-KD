#!/usr/bin/env python3
"""Reuse the frozen target facts and baseline review; never regenerate the rubric."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.review_information_context import read, sha, template, summarize

VARIANTS = ('direct4', 'grounded4')


def seeded_template(manifest, results, sheets, previous, variants=VARIANTS):
    result = template(manifest, results, sheets, variants)
    prior = {c['case_id']: c for c in previous['cases']}
    if len(prior) != len(previous['cases']) or set(prior) != {c['id'] for c in manifest['cases']}:
        raise ValueError('different prior review membership')
    if previous['source_sha256']['manifest_sha256'] != manifest['parent_manifest_sha256']:
        raise ValueError('prior facts are not bound to the frozen parent')
    if previous['source_sha256']['results_sha256'] != manifest['parent_results_sha256']:
        raise ValueError('prior baseline results changed')
    for c in result['cases']:
        old = prior[c['case_id']]
        base = old['reviews']['direct4']
        if (old['contact_sheet'] != c['contact_sheet'] or
                base['text'] != c['reviews']['direct4']['text'] or
                base['generation_error'] != c['reviews']['direct4']['generation_error']):
            raise ValueError('baseline or image sheet changed')
        c['visible_target_facts'] = copy.deepcopy(old['visible_target_facts'])
        c['reviews']['direct4'] = copy.deepcopy(base)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--previous-review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--review', type=Path)
    p.add_argument('--variant', choices=['grounded4', 'minimal4'], default='grounded4')
    args = p.parse_args()
    m, r = read(args.root/'manifest.json'), read(args.root/'results.json')
    binding = {'manifest_sha256': sha(args.root/'manifest.json'),
               'results_sha256': sha(args.root/'results.json'),
               'contact_sheets_sha256': sha(args.root/'contact-sheets.json')}
    if r['manifest_sha256'] != binding['manifest_sha256']:
        raise ValueError('result/manifest mismatch')
    previous = read(args.previous_review)
    variants = ('direct4', args.variant)
    seeded = seeded_template(m, r, read(args.root/'contact-sheets.json'), previous, variants)
    if args.review:
        review = read(args.review)
        if (review['source_sha256'] != binding or
                review['previous_review_sha256'] != sha(args.previous_review)):
            raise ValueError('review source changed')
        old = {x['case_id']: x for x in seeded['cases']}
        for c in review['cases']:
            ref = old[c['case_id']]
            if (c['visible_target_facts'] != ref['visible_target_facts'] or
                    c['reviews']['direct4'] != ref['reviews']['direct4']):
                raise ValueError('frozen target facts or baseline review changed')
        result = summarize(m, r, review, variants)
        result['review_sha256'] = sha(args.review)
    else:
        result = seeded
    result.update(source_sha256=binding, previous_review_sha256=sha(args.previous_review),
                  review_script_sha256=sha(Path(__file__)))
    with args.output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')


if __name__ == '__main__':
    main()
