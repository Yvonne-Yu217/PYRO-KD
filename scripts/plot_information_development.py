#!/usr/bin/env python
"""Render the audited development ablation; no test estimates or quality claims."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('docs/information-value-results'))
    args = p.parse_args()
    data = json.loads((args.root/'development-coverage-revision.json').read_text())
    rows = {(r['condition'], r['prior'], r['revision']): r for r in data['summary']}
    names = ['U-shared', 'A_cue-shared', 'AV_v2-shared', 'V-flat', 'AV-flat', 'AV-hierarchical']
    labels = ['Uniform', 'Audio cue', 'Teammate AV', 'New V / flat', 'New AV / flat', 'New AV / hierarchical']
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    x = np.arange(len(names))
    for ax, prior in zip(axes, ('P0', 'P1')):
        for shift, version, color, label in [(-.19, 'v4', '#b56b34', 'Original audio judge'),
                                            (.19, 'v5', '#236a8f', 'Concrete evidence judge')]:
            values = [rows[name, prior, version]['macro_f1'] for name in names]
            bars = ax.barh(x+shift, values, height=.35, color=color, label=label)
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
        ax.set_title(prior, fontweight='bold')
        ax.set_xlim(0, .37)
        ax.set_xlabel('Final playable-caption temporal F1')
        ax.set_yticks(x, labels)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.15)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(.61, 1.01))
    fig.suptitle('Coverage correction removes a harmful penalty', x=.58, y=1.075, fontsize=14)
    fig.text(.02, -.025, '10 development clips. Measured TTS at 1.2×. Shared controls retain their own candidate shortlists.\n'
             'Revised AV matches V here; timing agreement does not establish semantic quality.', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .95))
    for suffix in ('png', 'pdf'):
        fig.savefig(args.root/f'development-coverage-revision.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
