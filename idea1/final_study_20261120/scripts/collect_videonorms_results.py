"""Complete seven-model secondary analysis; no partial-seed conclusions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from score_videonorms import COHORT, COHORT_SHA, CONDITIONS, score, validate_predictions

SEEDS = (17, 29, 43)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cell(path, arm, seed):
    run = json.loads((path/'run.json').read_text())
    identity = json.loads((path/'identity.json').read_text())
    if run['status'] != 'complete' or run['completed'] != 392:
        raise ValueError('Complete392 cell required')
    if (identity['arm'], identity['seed'], identity['cohort_sha256']) != (arm, seed, COHORT_SHA):
        raise ValueError('Wrong model or cohort')
    if identity['conditions'] != list(CONDITIONS):
        raise ValueError('Condition protocol changed')
    if seed is not None and (not identity.get('checkpoint_sha256') or
                             not identity.get('training_receipt_sha256')):
        raise ValueError('Final adapter provenance required')
    files = sorted(path.glob('*__*.json'))
    rows = [json.loads(f.read_text()) for f in files]
    recomputed = score(rows)
    if recomputed != json.loads((path/'score.json').read_text()):
        raise ValueError('Saved score does not reproduce from predictions')
    receipt = {'identity': identity, 'run_sha256': sha(path/'run.json'),
               'identity_sha256': sha(path/'identity.json'),
               'prediction_hashes': {f.name: sha(f) for f in files}}
    return rows, recomputed, receipt


def paired_summary(differences, samples):
    if differences.shape != (3, 98) or not np.isfinite(differences).all():
        raise ValueError('All three paired seeds and98 items required')
    per_item = differences.mean(axis=0)
    return dict(mean=float(per_item.mean()),
        seed_differences={str(s): float(d.mean()) for s,d in zip(SEEDS,differences)},
        ci95=np.percentile([per_item[idx].mean() for idx in samples], [2.5,97.5]).tolist())


def collect(root):
    if sha(COHORT) != COHORT_SHA:
        raise ValueError('Frozen cohort changed')
    gold = [json.loads(s) for s in COHORT.read_text().splitlines()]
    labels = np.array([r['label'] for r in gold])
    groups = np.array([r['group_id'] for r in gold])
    names = sorted(set(groups))
    assert len(gold) == 98 and len(names) == 7
    seed = int.from_bytes(hashlib.sha256(b'videonorms_secondary_bootstrap_v1|20261120').digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(names,len(names))])
               for _ in range(2000)]
    output = dict(scope='secondary descriptive; not the primary H1 test or publication verdict',
                  cohort_sha256=COHORT_SHA, bootstrap_seed=seed, models={}, paired_nll={})
    losses = {}
    reference = None
    for arm, training_seed in [('base',None)]+[(a,s) for s in SEEDS for a in ('curriculum','mixture')]:
        name = 'delta_videonorms_base_v1' if arm == 'base' else f'delta_videonorms_{arm}_{training_seed}_v1'
        rows, summary, receipt = load_cell(root/name, arm, training_seed)
        identity = receipt['identity']
        shared = {k:identity[k] for k in ('cohort_sha256','profile_sha256','frame_manifest_sha256','code','conditions')}
        if reference is not None and shared != reference:
            raise ValueError('Model comparisons require identical input, runtime and evaluation code')
        reference = shared
        logs = validate_predictions(gold,rows)
        losses[arm,training_seed] = {c:-lp[np.arange(98),labels] for c,lp in logs.items()}
        output['models'][f'{arm}_{training_seed}'] = dict(score=summary,receipt=receipt)
    for condition in CONDITIONS:
        differences = np.stack([losses['curriculum',s][condition]-losses['mixture',s][condition] for s in SEEDS])
        output['paired_nll'][condition] = paired_summary(differences,samples)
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
