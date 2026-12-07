#!/usr/bin/env python3
"""Plot the verified full semantic matrix's predeclared paired comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'docs/full-matrix-results'
PANELS = [
    ('reframed-test', 'REFRAMED: 10 movies', [
        'Coverage hierarchy - AV_v2', 'Coverage hierarchy - flat', 'AV hierarchy - V hierarchy']),
    ('ego-heldout', 'EgoSchema: 490 videos', [
        'Coverage flat - uniform', 'Coverage hierarchy - uniform', 'Coverage hierarchy - flat']),
    ('video-mme', 'Video-MME: 12 videos', [
        'Coverage hierarchy - AV_v2', 'Coverage hierarchy - flat', 'AV hierarchy - V hierarchy']),
]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7), layout='constrained')
    for ax, (dataset, title, labels) in zip(axes, PANELS):
        report = json.loads((ROOT / (dataset + '-matrix-report.json')).read_text())
        for i, row in enumerate(report['paired_contrasts']):
            x, low, high = [100 * row[k] for k in ('mean_diff', 'ci_low', 'ci_high')]
            y = 2 - i
            ax.errorbar(x, y, xerr=[[x - low], [high - x]], fmt='o',
                        color='#245978', capsize=4, markersize=5)
            ax.annotate(f"Holm p = {row['holm_p']:.3f}", (.98, y - .24),
                        xycoords=('axes fraction', 'data'), ha='right', fontsize=8,
                        color='#555555')
        ax.axvline(0, color='#999999', linewidth=1, linestyle='--')
        ax.set_yticks([2, 1, 0], labels, fontsize=8)
        ax.set_ylim(-.65, 2.5)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Difference (percentage points)', fontsize=9)
        ax.grid(axis='x', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Full semantic matrix: planned paired contrasts with 95% bootstrap intervals', fontsize=13)
    out = ROOT / 'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'primary-contrasts.pdf')
    fig.savefig(out / 'primary-contrasts.png', dpi=160)


if __name__ == '__main__':
    main()
