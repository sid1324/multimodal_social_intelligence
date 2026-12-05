"""Plot the complete, hash-validated six-cell primary comparison; no partial tier."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from collect_h1_results import collect
from score_h1 import analyze, SEEDS


def render(result, output, *, provenance_note, synthetic=False):
    if output.exists():
        raise ValueError('Preserve existing figures; use a new output path')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), gridspec_kw={'width_ratios': [1, 1.15]})
    colors = {'mixture': '#bd6a20', 'curriculum': '#17658a'}
    for y, seed in enumerate(SEEDS):
        values = [100*result['arm_seed_accuracy'][f'{arm}_{seed}'] for arm in ('mixture', 'curriculum')]
        axes[0].plot(values, [y, y], color='#a5a5a5', lw=1.5, zorder=1)
        for arm, value in zip(('mixture', 'curriculum'), values):
            axes[0].scatter(value, y, color=colors[arm], label=arm.title() if y == 0 else None, zorder=2)
        axes[1].scatter(100*result['seed_differences'][str(seed)], y, color=colors['curriculum'])
    axes[0].set(yticks=range(3), yticklabels=[f'Seed {s}' for s in SEEDS],
                xlabel='Joint accuracy (%)', title='Matched training seeds', ylim=(2.6, -.6))
    axes[0].legend(loc='best', frameon=False, fontsize=9)
    boot = result['bootstrap']
    mean = 100*sum(result['seed_differences'].values())/3
    lo, hi = 100*boot['ci_low'], 100*boot['ci_high']
    axes[1].plot([lo, hi], [3, 3], color='#222222', lw=2)
    axes[1].scatter(mean, 3, color='#222222', marker='D', zorder=3)
    axes[1].axvline(0, color='#777777', ls='--', lw=.9)
    axes[1].set(yticks=range(4), yticklabels=[f'Seed {s}' for s in SEEDS]+['Mean + 95% CI'],
                xlabel='Curriculum minus mixture (percentage points)',
                title='Paired effect', ylim=(3.6, -.6))
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.15)
    title = 'SYNTHETIC LAYOUT PREVIEW — NOT STUDY RESULTS' if synthetic else 'H1: fixed EgoNormia 400-item comparison'
    fig.suptitle(title, fontsize=12)
    foot = ('Source-group 95% bootstrap interval conditions on these three seeds; seed points have no intervals.\n'
            + provenance_note)
    fig.text(.08, .035, foot, fontsize=8, color='#444444', va='bottom')
    fig.tight_layout(rect=(0, .15, 1, .93))
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed43-colab', action='store_true')
    ap.add_argument('--seed29-43-colab', action='store_true')
    args = ap.parse_args()
    if args.seed43_colab and args.seed29_43_colab:
        ap.error('Choose exactly one runtime fallback policy')
    data = collect(args.runs_root, args.seed43_colab, args.seed29_43_colab)
    result = analyze(data)
    note = ('Group provenance remains provisional; this figure does not establish publication readiness.'
            if data.get('group_provenance_status') != 'verified'
            else 'Statistical support alone does not establish novelty or publication readiness.')
    if args.seed29_43_colab:
        note = 'NCSA: seed17; Colab: seeds29/43. Driver differs between pairs; no driver-invariance claim.\n' + note
    elif args.seed43_colab:
        note = 'NCSA: seeds17/29; Colab: seed43. Driver differs between pairs; no driver-invariance claim.\n' + note
    render(result, args.output, provenance_note=note)
    print(json.dumps({'figure': str(args.output), 'complete_cells': 6, 'items_per_cell': 400}))
