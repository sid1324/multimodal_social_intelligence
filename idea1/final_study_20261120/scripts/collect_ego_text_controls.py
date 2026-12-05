"""Descriptive visual/text-only sensible-set controls from the six full Ego runs.

Uses already-generated predictions. Never substitutes sensible-set IoU for the
primary joint action/justification endpoint, or reports a text-only joint score.
"""
import argparse
import json
from pathlib import Path

from collect_h1_results import collect, load_cell, cell_path, ROOT, sha, score_arm
from grounded_norm_sft.data.egonormia import load_final_data_1853


def paired_scores(gold, rows, ids, arm):
    for row in rows:
        for condition in ('sensible', 'sensible_text_only'):
            generation = row.get(condition)
            if not isinstance(generation, dict) or not isinstance(generation.get('raw'), str):
                raise ValueError(f'Missing or malformed {condition} generation: {row.get("id")}')
    visual = score_arm(gold, rows, ids, arm)
    text = score_arm(gold, rows, ids, arm, task='sensible_text_only')
    paired = [dict(id=v['id'], visual_iou=v['iou'], text_only_iou=t['iou'],
                   visual_minus_text_iou=v['iou']-t['iou'],
                   visual_valid=v['sensible_valid'], text_only_valid=t['sensible_valid'])
              for v, t in zip(visual['per_item'], text['per_item'])]
    return dict(visual_summary=visual['summary'], text_only_summary=text['summary'],
                visual_minus_text_iou=sum(r['visual_minus_text_iou'] for r in paired)/len(ids),
                per_item=paired)


def collect_controls(runs_root, seed43_colab=False, seed29_colab=False):
    primary = collect(runs_root, seed43_colab, seed29_colab)  # All six full400 and the explicit runtime policy.
    gold = load_final_data_1853(ROOT.parent/'analysis1_verified/data/egonormia/final_data.json',
                               verify_pin=True)['items']
    cells = []
    for receipt in primary['receipts']:
        arm, seed = receipt['arm'], receipt['seed']
        path = cell_path(runs_root, arm, seed, seed43_colab, seed29_colab)
        identity, rows = load_cell(path, arm, seed, primary['ids'])
        if identity != receipt['identity'] or sha(path/'manifest.json') != receipt['manifest_sha256']:
            raise ValueError('Cell changed during collection')
        cells.append(dict(arm=arm, seed=seed, manifest_sha256=receipt['manifest_sha256'],
                          **paired_scores(gold, rows, primary['ids'], arm)))
    return dict(status='complete_descriptive', endpoint='sensible_set_iou',
                scope='Existing text-only sensible-set prompt; no text-only action/justification inference.',
                uncertainty='Point summaries only; no new confirmatory significance criterion.',
                ids=primary['ids'], runs=cells, receipts=primary['receipts'],
                runtime_policy=primary['runtime_policy'], runtime_scope=primary['runtime_scope'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed43-colab', action='store_true')
    ap.add_argument('--seed29-43-colab', action='store_true')
    args = ap.parse_args()
    if args.seed43_colab and args.seed29_43_colab:
        ap.error('Choose exactly one runtime fallback policy')
    result = collect_controls(args.runs_root, args.seed43_colab, args.seed29_43_colab)
    with args.output.open('x') as out:
        out.write(json.dumps(result, indent=2)+'\n')
