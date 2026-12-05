"""Secondary three-seed curriculum-minus-reverse analysis; never a primary gate."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_h1_results import ROOT, sha, load_cell, score_arm, load_final_data_1853
from score_h1 import COHORT_PATH, COHORT_SHA256, SEEDS, BOOT_SEED
from grounded_norm_sft.metrics.bootstrap import cluster_bootstrap


def summarize(ids, groups, runs):
    if not ids or len(set(ids)) != len(ids) or set(groups) != set(ids):
        raise ValueError('Unique complete IDs and matching groups required')
    if any(not isinstance(g, str) or not g for g in groups.values()) or len(set(groups.values())) < 2:
        raise ValueError('At least two nonempty source groups required')
    expected = {(a, s) for a in ('curriculum', 'reverse') for s in SEEDS}
    if set(runs) != expected:
        raise ValueError('All three matched curriculum/reverse pairs required')
    arrays = {}
    for key, rows in runs.items():
        if len(rows) != len(ids) or [r['id'] for r in rows] != ids:
            raise ValueError('Complete ordered per-item rows required')
        values = [r['joint_correct'] for r in rows]
        if any(type(v) not in (int, float) or v not in (0, 1) for v in values):
            raise ValueError('Finite binary joint correctness required')
        arrays[key] = np.asarray(values, dtype=float)
    diffs = np.stack([arrays['curriculum', s] - arrays['reverse', s] for s in SEEDS])
    means = diffs.mean(axis=1)
    return dict(schema='h1_reverse_secondary_v1', contrast='curriculum minus reverse',
                metric='joint_action_justification_accuracy',
                bootstrap=cluster_bootstrap(diffs.mean(axis=0), [groups[i] for i in ids],
                                            reps=2000, seed=BOOT_SEED),
                seed_differences=dict(zip(map(str, SEEDS), means.tolist())),
                seed_difference_sd=float(means.std(ddof=1)),
                arm_seed_accuracy={f'{a}_{s}': float(v.mean()) for (a, s), v in arrays.items()},
                interpretation='Secondary descriptive control; unadjusted source-cluster interval conditional on three seeds. Does not replace the primary mixture comparison or establish publication readiness.')


def collect_and_analyze(runs_root):
    if sha(COHORT_PATH) != COHORT_SHA256:
        raise ValueError('Frozen cohort changed')
    ids = json.loads(COHORT_PATH.read_text())['ids']
    if len(ids) != 400:
        raise ValueError('Full400 required')
    gold = load_final_data_1853(ROOT.parent/'analysis1_verified/data/egonormia/final_data.json', verify_pin=True)['items']
    runs, receipts, reference = {}, [], None
    for seed in SEEDS:
        for arm in ('curriculum', 'reverse'):
            path = runs_root/f'delta_ego_{arm}_{seed}_v1'
            identity, rows = load_cell(path, arm, seed, ids)
            shared = {k: identity[k] for k in ('protocol', 'cohort', 'cohort_sha256',
                                               'media_sha256', 'profile_sha256', 'script_sha256')}
            if reference is not None and reference != shared:
                raise ValueError('Matched evaluation code, media and runtime required')
            reference = shared
            runs[arm, seed] = score_arm(gold, rows, ids, arm)['per_item']
            receipts.append(dict(arm=arm, seed=seed, identity=identity,
                                 manifest_sha256=sha(path/'manifest.json')))
    result = summarize(ids, {i: i.split('_')[0] for i in ids}, runs)
    result.update(receipts=receipts, cohort_sha256=COHORT_SHA256,
                  group_provenance='Author UUID convention verified; exact original metadata join unresolved.',
                  analysis_code_sha256=sha(Path(__file__)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve prior analysis; use a new output path')
    result = collect_and_analyze(args.runs_root)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2)+'\n')
