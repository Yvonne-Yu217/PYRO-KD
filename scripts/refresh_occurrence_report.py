#!/usr/bin/env python3
"""Render complete frozen occurrence results; never turn pending work into zero."""
import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'docs/occurrence-results'
OUT = REPO / 'docs/information-value-report'
DATASETS = ('reframed-test', 'ego-heldout', 'video-mme')


def main():
    paths = {d: ROOT / f'{d}-matrix-report.json' for d in DATASETS}
    absent = [d for d, p in paths.items() if not p.exists()]
    provenance = {'missing_datasets': absent, 'sources': {
        d: hashlib.sha256(p.read_bytes()).hexdigest() for d, p in paths.items() if p.exists()}}
    (OUT / 'occurrence-table-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    if absent:
        (OUT / 'occurrence-full-results.tex').write_text(
            'Full occurrence evaluation remains pending; no test score is inferred from development results.\n')
        print('Pending: ' + ', '.join(absent))
        return
    reports = {d: json.loads(p.read_text()) for d, p in paths.items()}
    assert all(r['status'] == 'complete matrix evaluated' for r in reports.values())
    ad = {r['condition']: r for r in reports['reframed-test']['summary']['P0']}
    ego, long = (reports[d]['summary'] for d in ('ego-heldout', 'video-mme'))
    rows = []
    for objective, label in [('coverage', 'Global coverage'), ('occurrence', 'Occurrence'),
                              ('weighted-occurrence', 'Weighted occurrence')]:
        for mode in ('flat', 'hierarchical'):
            name = objective + '-' + mode
            rows.append((label + (' flat' if mode == 'flat' else ' hierarchy'),
                         ad['AV-' + name]['macro_f1'], ego['V-' + name]['correct'], long['AV-' + name]['correct']))
    rows += [('Uniform', ad['U-shared']['macro_f1'], ego['U-matched']['correct'], long['U-matched']['correct']),
             ('A_cue', ad['A_cue-shared']['macro_f1'], None, long['A_cue-shared']['correct']),
             ('AV_v2', ad['AV_v2-shared']['macro_f1'], None, long['AV_v2-shared']['correct'])]
    with (ROOT / 'full-primary-summary.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'reframed_p0_macro_f1', 'ego_correct_of_490', 'video_mme_correct_of_36'])
        writer.writerows(rows)
    lines = [r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{lrrr}', r'\toprule', r'Method & AD F1 & Ego /490 & Long /36\\', r'\midrule']
    for name, f1, e, v in rows:
        lines.append(name.replace('_', r'\_') + f' & {f1:.3f} & {e if e is not None else "--"} & {v}' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Full occurrence matrix, with AV for AD and long QA and V for silent EgoSchema. All V/AV and P0/P1 cells are retained in the accompanying per-example artifacts.}',
              r'\end{table}']
    for d, label in [('reframed-test', 'REFRAMED'), ('ego-heldout', 'EgoSchema'), ('video-mme', 'Video-MME')]:
        r = reports[d]['paired_contrasts'][0]
        significant = sum(x['holm_p'] < .05 for x in reports[d]['paired_contrasts'])
        lines.append(label + ': weighted occurrence hierarchy minus global coverage hierarchy is '
                     + f"{100*r['mean_diff']:.2f} percentage points, 95\\% interval "
                     + f"[{100*r['ci_low']:.2f},{100*r['ci_high']:.2f}], "
                     + f"$p_{{\\mathrm{{Holm}}}}={r['holm_p']:.3f}$. "
                     + f'{significant} of four planned contrasts have adjusted $p<0.05$.')
    (OUT / 'occurrence-full-results.tex').write_text('\n'.join(lines) + '\n')
    print('Rendered all three complete datasets.')


if __name__ == '__main__':
    main()
