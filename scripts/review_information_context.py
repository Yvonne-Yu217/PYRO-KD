#!/usr/bin/env python3
"""Prepare a complete visual-review sheet and evaluate the development gate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

VARIANTS = ('direct4', 'direct8', 'dense4', 'dense8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def bound_rows(manifest, results, variants=VARIANTS):
    if not variants or variants[0] != "direct4" or len(set(variants)) != len(variants):
        raise ValueError("variants require direct4 baseline and distinct alternatives")
    expected = {(c['id'], v) for c in manifest['cases'] for v in variants}
    rows = {(r['case_id'], r['variant']): r for r in results['rows']}
    if len(rows) != len(results['rows']) or set(rows) != expected:
        raise ValueError('missing, extra or duplicate result rows')
    return rows


def template(manifest, results, sheets, variants=VARIANTS):
    rows = bound_rows(manifest, results, variants)
    cases = []
    for case in manifest['cases']:
        cases.append({
            'case_id': case['id'], 'complete': False,
            'contact_sheet': sheets[case['id']],
            'visible_target_facts': None,
            'reviews': {v: {
                'text': rows[case['id'], v]['text'],
                'generation_error': rows[case['id'], v]['error'],
                'supported_fact_ids': None, 'unsupported_assertions': None,
                'missed_visible_events': None, 'compression_losses': None,
                'notes': None,
            } for v in variants}})
    return {
        'reviewer_type': 'agent_visual_review', 'reviewer': None,
        'instructions': (
            'Inspect every contact sheet. Define distinct informative facts visible in TARGET '
            'frames, with id, description and evidence_frames (1-based contact-sheet positions). '
            'Context can clarify a fact but cannot move an action into the target. '
            'For each variant record supported fact IDs, unsupported assertions, missed visible '
            'events, compression losses and notes. Use empty lists when none; null means unreviewed. '
            'A generation failure retains an empty supported-fact list. Same-model support labels '
            'do not replace visual review. Mark complete only after reviewing every declared variant.'),
        'cases': cases,
    }


def summarize(manifest, results, review, variants=VARIANTS):
    rows = bound_rows(manifest, results, variants)
    cases = {c['id']: c for c in manifest['cases']}
    reviewed = {c['case_id']: c for c in review['cases']}
    if len(reviewed) != len(review['cases']) or set(reviewed) != set(cases):
        raise ValueError('review must contain every frozen case exactly once')
    if review['reviewer_type'] != 'agent_visual_review' or not review.get('reviewer'):
        raise ValueError('identify the agent visual reviewer')
    for ident, entry in reviewed.items():
        if entry['complete'] is not True or not isinstance(entry['visible_target_facts'], list):
            raise ValueError('incomplete review: '+ident)
        case = cases[ident]
        targets = {f['path'] for f in case['target_frames']}
        positions = {i+1 for i, f in enumerate(case['context_frames']) if f['path'] in targets}
        facts = entry['visible_target_facts']
        ids = {f['id'] for f in facts}
        if len(ids) != len(facts):
            raise ValueError('duplicate visible fact: '+ident)
        for fact in facts:
            if (not fact['id'] or not fact['description'].strip() or not fact['evidence_frames']
                    or not set(fact['evidence_frames']) <= positions):
                raise ValueError('fact requires target-frame evidence: '+ident)
        if set(entry['reviews']) != set(variants):
            raise ValueError('all declared variants must be reviewed: '+ident)
        for v, r in entry['reviews'].items():
            result = rows[ident, v]
            if r['text'] != result['text'] or r['generation_error'] != result['error']:
                raise ValueError('reviewed output differs from inference: '+ident)
            for key in ('supported_fact_ids', 'unsupported_assertions',
                        'missed_visible_events', 'compression_losses'):
                if not isinstance(r[key], list):
                    raise ValueError('unreviewed field: '+ident+' '+v+' '+key)
            if (not isinstance(r['notes'], str) or not set(r['supported_fact_ids']) <= ids
                    or len(set(r['supported_fact_ids'])) != len(r['supported_fact_ids'])
                    or (result['error'] and r['supported_fact_ids'])):
                raise ValueError('invalid supported facts or notes: '+ident+' '+v)
    cohorts = {}
    for cohort in ('systematic', 'regression'):
        selected = [c for c in cases.values() if cohort in c['cohorts']]
        comparisons = {}
        for variant in variants[1:]:
            counts = Counter()
            gain_videos = set()
            details = []
            for case in selected:
                ident = case['id']
                base, alt = (reviewed[ident]['reviews'][v] for v in ('direct4', variant))
                gained = sorted(set(alt['supported_fact_ids'])-set(base['supported_fact_ids']))
                lost = sorted(set(base['supported_fact_ids'])-set(alt['supported_fact_ids']))
                counts['gain_cases'] += bool(gained)
                counts['loss_cases'] += bool(lost)
                counts['mixed_cases'] += bool(gained and lost)
                if gained:
                    gain_videos.add(case['video_id'])
                for label, r in (('baseline', base), ('variant', alt)):
                    counts[label+'_unsupported_cases'] += bool(r['unsupported_assertions'])
                    counts[label+'_failures'] += bool(r['generation_error'])
                details.append({'case_id':ident, 'gained_fact_ids':gained, 'lost_fact_ids':lost})
            eligible = (counts['gain_cases'] > counts['loss_cases'] and len(gain_videos) >= 3
                        and counts['variant_unsupported_cases'] <= counts['baseline_unsupported_cases']
                        and counts['variant_failures'] <= counts['baseline_failures'])
            comparisons[variant] = {
                **dict(counts), 'gain_video_ids':sorted(gain_videos), 'cases':details,
                'passes_development_gate': eligible if cohort == 'systematic' else None,
            }
        cohorts[cohort] = {'case_count':len(selected), 'comparisons':comparisons}
    if cohorts['systematic']['case_count'] != 20:
        raise ValueError('expected twenty frozen systematic cases')
    return {'reviewer_type':review['reviewer_type'], 'reviewer':review['reviewer'],
            'scope':'Development visual review; regression cohort reported separately',
            'gate_definition': (
                'A gain case retains at least one additional supported target fact; a loss case '
                'drops at least one. Mixed cases count in both. Require more gain than loss '
                'cases, gains on at least three videos, and no increase in unsupported-assertion '
                'cases or generation failures. Passing supports a further development test.'),
            'cohorts':cohorts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--review', type=Path)
    p.add_argument('--variants', nargs='+', default=VARIANTS,
                   choices=(*VARIANTS, 'target_last8', 'grounded4'))
    args = p.parse_args()
    manifest_path, results_path = args.root/'manifest.json', args.root/'results.json'
    manifest, results = read(manifest_path), read(results_path)
    binding = {'manifest_sha256':sha(manifest_path), 'results_sha256':sha(results_path),
               'contact_sheets_sha256':sha(args.root/'contact-sheets.json')}
    if results['manifest_sha256'] != binding['manifest_sha256']:
        raise ValueError('result/manifest mismatch')
    if args.review:
        review = read(args.review)
        if review['source_sha256'] != binding:
            raise ValueError('review/source mismatch')
        report = summarize(manifest, results, review, args.variants)
        report['review_sha256'] = sha(args.review)
    else:
        report = template(manifest, results, read(args.root/'contact-sheets.json'), args.variants)
    report['source_sha256'] = binding
    report['review_script_sha256'] = sha(Path(__file__))
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
