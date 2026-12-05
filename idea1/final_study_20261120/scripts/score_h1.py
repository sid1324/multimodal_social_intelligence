"""Strict three-seed H1 analysis of outputs from the existing Ego scorer.

Input JSON: ids, groups (id->verified source), group_provenance, and runs.
Each run has arm, seed, and per_item from metrics.ego.score_arm. This
aggregator does not reparse generations or infer missing predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.metrics.bootstrap import cluster_bootstrap

SEEDS = (17, 29, 43)
ARMS = ('curriculum', 'mixture')
BOOT_SEED = int.from_bytes(hashlib.sha256(b'h1_ego_bootstrap_v1|20261120').digest()[:8], 'big')
COHORT_PATH = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft/provenance/egonormia_eval_ids_v1.json'
COHORT_SHA256 = '51d2b3b34712b5e04f423b3bf01373c4b2b4bf7b8add3776db7a693792c9a079'


def validate_production_cohort(data):
    if hashlib.sha256(COHORT_PATH.read_bytes()).hexdigest() != COHORT_SHA256:
        raise ValueError('Frozen cohort file changed')
    frozen = json.loads(COHORT_PATH.read_text())['ids']
    if len(frozen) != 400 or data['ids'] != frozen:
        raise ValueError('Production scoring requires the complete frozen400 in its recorded order')


def analyze(data):
    ids = data['ids']
    if not ids or len(ids) != len(set(ids)) or any(not isinstance(i, str) for i in ids):
        raise ValueError('Nonempty unique string IDs required')
    groups = data['groups']
    if set(groups) != set(ids) or any(not isinstance(g, str) or not g for g in groups.values()):
        raise ValueError('Exactly one nonempty source group required per ID')
    if not data.get('group_provenance') or len(set(groups.values())) < 2:
        raise ValueError('Source provenance and at least two independent groups required')
    runs = {}
    for run in data['runs']:
        key = (run['arm'], run['seed'])
        if key in runs or key not in {(a, s) for a in ARMS for s in SEEDS}:
            raise ValueError('Duplicate or unexpected arm/seed')
        rows = run['per_item']
        indexed = {r['id']: r for r in rows}
        if len(indexed) != len(rows) or set(indexed) != set(ids):
            raise ValueError('Missing, extra or duplicate predictions; no subset scoring')
        vals = [indexed[i]['joint_correct'] for i in ids]
        if any(type(v) not in (int, float) or v not in (0, 1) for v in vals):
            raise ValueError('Joint correctness must be binary and finite')
        runs[key] = np.asarray(vals, dtype=np.float64)
    if set(runs) != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError('All six matched arm/seed cells required')
    diffs = np.stack([runs['curriculum', s] - runs['mixture', s] for s in SEEDS])
    estimates = diffs.mean(axis=1)
    boot = cluster_bootstrap(diffs.mean(axis=0), [groups[i] for i in ids], reps=2000, seed=BOOT_SEED)
    return {
        'schema': 'h1_joint_analysis_v1', 'metric': 'joint_action_justification_accuracy',
        'contrast': 'curriculum minus mixture', 'bootstrap': boot,
        'seed_differences': dict(zip(map(str, SEEDS), estimates.tolist())),
        'seed_difference_sd': float(estimates.std(ddof=1)),
        'seed_difference_range': [float(estimates.min()), float(estimates.max())],
        'arm_seed_accuracy': {f'{a}_{s}': float(runs[a, s].mean()) for a in ARMS for s in SEEDS},
        'primary_support_criterion_passed': bool(boot['ci_low'] > 0 and np.all(estimates > 0)),
        'interpretation': 'Source-cluster uncertainty conditional on these three seeds; not a publication verdict.',
        'group_provenance': data['group_provenance'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    validate_production_cohort(data)
    result = analyze(data)
    result['cohort_sha256'] = COHORT_SHA256
    result['input_sha256'] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
