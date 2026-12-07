#!/usr/bin/env python3
"""Plot all four frozen occurrence contrasts, with explicit development scope."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'docs/occurrence-results'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    panels = [('reframed-dev', 'REFRAMED development'), ('ego-pilot', 'EgoSchema pilot')] if args.development else [
        ('reframed-test', 'REFRAMED test'), ('ego-heldout', 'EgoSchema held-out'), ('video-mme', 'Video-MME diagnostic')]
    paths = [ROOT / f'{dataset}-matrix-report.json' for dataset, _ in panels]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit('Pending reports: ' + ', '.join(missing))
    cfg = json.loads((REPO / 'configs/occurrence_matrix.json').read_text())
    fig, axes = plt.subplots(1, len(panels), figsize=(5.1 * len(panels), 4.1), layout='constrained')
    for ax, (dataset, title), path in zip(axes, panels, paths):
        report = json.loads(path.read_text())
        assert report['status'] == 'complete matrix evaluated'
        pairs = cfg['ego_contrasts' if dataset.startswith('ego-') else 'ad_and_long_contrasts']
        contrasts = report['paired_contrasts']
        assert [(r['a'], r['b']) for r in contrasts] == [tuple(p) for p in pairs]
        labels = ['Global coverage hierarchy', 'Unweighted occurrence hierarchy',
                  'Weighted occurrence flat', 'Uniform' if dataset.startswith('ego-') else 'AV_v2']
        for i, row in enumerate(contrasts):
            x, low, high = [100 * row[k] for k in ('mean_diff', 'ci_low', 'ci_high')]
            y = 3 - i
            ax.hlines(y, low, high, color='#245978', linewidth=1.5)
            ax.plot(x, y, 'o', color='#245978', markersize=5)
            ax.annotate(f"Holm p = {row['holm_p']:.3f}", (.98, y - .27),
                        xycoords=('axes fraction', 'data'), ha='right', fontsize=8)
        ax.axvline(0, color='#999999', linewidth=1, linestyle='--')
        ax.set_yticks([3, 2, 1, 0], labels, fontsize=8)
        ax.set_ylim(-.65, 3.6)
        ax.set_title(f"{title}\n{contrasts[0]['clusters']} resampling clusters", fontsize=10)
        ax.set_xlabel('Difference (percentage points)', fontsize=9)
        ax.grid(axis='x', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    scope = 'Development only' if args.development else 'Full occurrence evaluation'
    fig.suptitle(scope + ': weighted occurrence hierarchy minus each comparator\n'
                 'Pointwise 95% bootstrap intervals; Holm correction within each four-test family', fontsize=11)
    out = ROOT / 'figures'
    out.mkdir(exist_ok=True)
    stem = 'development-contrasts' if args.development else 'full-contrasts'
    fig.savefig(out / (stem + '.pdf'))
    fig.savefig(out / (stem + '.png'), dpi=160)
    (out / (stem + '-sources.json')).write_text(json.dumps({
        str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
