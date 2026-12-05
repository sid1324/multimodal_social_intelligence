"""Descriptive final-retention comparisons; require the full matched H1 tier."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from score_retention import MANIFEST_SHA, score

SEEDS = (17, 29, 43)
METRICS = ('conditional_vote_nll', 'full_vocabulary_vote_nll',
           'valid_answer_mass', 'brier', 'accuracy', 'macro_f1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_score(actual, saved):
    """Allow only floating-point roundoff, never label/count/schema changes."""
    if isinstance(actual, dict):
        if not isinstance(saved, dict) or actual.keys() != saved.keys():
            raise ValueError('Score schema mismatch')
        for key in actual:
            check_score(actual[key], saved[key])
    elif isinstance(actual, list):
        if not isinstance(saved, list) or len(actual) != len(saved):
            raise ValueError('Score list mismatch')
        for a, b in zip(actual, saved):
            check_score(a, b)
    elif isinstance(actual, float):
        if not isinstance(saved, (float, int)) or not math.isfinite(actual) or not math.isfinite(saved) or abs(actual-saved) > 1e-14:
            raise ValueError('Score numerical mismatch')
    elif actual != saved:
        raise ValueError('Score discrete value mismatch')


def load_cell(path, arm, seed):
    run = json.loads((path/'run.json').read_text())
    identity = json.loads((path/'identity.json').read_text())
    if run['status'] != 'complete' or run['completed'] != 2291:
        raise ValueError('Complete2291 retention cell required')
    if (identity['arm'], identity['seed'], identity['cohort_sha256']) != (arm, seed, MANIFEST_SHA):
        raise ValueError('Wrong arm, seed or cohort')
    if identity['tasks'] != ['normbank', 'normlens']:
        raise ValueError('Retention task protocol changed')
    if seed is not None and not all(identity.get(k) for k in ('checkpoint_sha256', 'training_receipt_sha256')):
        raise ValueError('Final adapter provenance required')
    files = sorted(path.glob('*__*.json'))
    rows = [json.loads(f.read_text()) for f in files]
    summary = score(rows)
    check_score(summary, json.loads((path/'score.json').read_text()))
    prompts = {f'{r["task"]}__{r["id"]}': r['prompt_sha256'] for r in rows}
    receipt = dict(identity=identity, run_sha256=sha(path/'run.json'),
                   identity_sha256=sha(path/'identity.json'),
                   prediction_hashes={f.name: sha(f) for f in files})
    return summary, prompts, receipt


def collect(root):
    output = dict(scope='Descriptive final-model retention; not stage-specific forgetting or the primary H1 test',
                  models={}, comparisons={})
    shared = None
    scores = {}
    for arm, seed in [('base', None)]+[(a,s) for s in SEEDS for a in ('curriculum','mixture')]:
        summary, prompts, receipt = load_cell(root/f'delta_retention_{arm}_{seed}_v1', arm, seed)
        identity = receipt['identity']
        contract = ({k: identity[k] for k in ('cohort_sha256','profile_sha256','code','tasks')}, prompts)
        if shared is not None and contract != shared:
            raise ValueError('Inputs, native runtime profile or evaluator code differ')
        shared = contract
        scores[arm,seed] = summary['tasks']
        output['models'][f'{arm}_{seed}'] = dict(score=summary,receipt=receipt)
    for task in ('normbank','normlens'):
        output['comparisons'][task] = {}
        for left,right in [('curriculum','mixture'),('curriculum','base'),('mixture','base')]:
            output['comparisons'][task][f'{left}_minus_{right}'] = {}
            for metric in METRICS:
                differences = [scores[left,s][task][metric]-scores[right,None if right=='base' else s][task][metric] for s in SEEDS]
                output['comparisons'][task][f'{left}_minus_{right}'][metric] = dict(
                    mean=float(np.mean(differences)), seed_differences=dict(zip(map(str,SEEDS),differences)),
                    seed_sd=float(np.std(differences,ddof=1)))
    return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = collect(args.runs_root)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
