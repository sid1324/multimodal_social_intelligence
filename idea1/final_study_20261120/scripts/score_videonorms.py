"""Fixed 98-row secondary evaluation; probabilities condition on native G/H logits.

All four input conditions must be present. No partial-cohort scoring is allowed.
Group bootstrap intervals are descriptive given seven independent test groups.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT/'data/prepared/benchmark_test.jsonl'
COHORT_SHA = '7be606a31af8fae0f7d3c39df45be85d2c93acbc69836302599490b529499d99'
CONDITIONS = ('visual_text', 'text_only', 'norm_only', 'frames_norm')


def metrics(y, logp):
    prediction = np.argmax(logp, axis=1)  # Exact ties select adherence (index zero).
    recall = [float(np.mean(prediction[y == c] == c)) if np.any(y == c) else None
              for c in (0, 1)]
    return {'binary_nll': float(-logp[np.arange(len(y)), y].mean()),
            'accuracy': float(np.mean(prediction == y)),
            'balanced_accuracy': float(np.mean(recall)) if None not in recall else None,
            'adherence_recall': recall[0], 'violation_recall': recall[1]}


def validate_predictions(gold, predictions):
    keys = {(r['id'], c) for r in gold for c in CONDITIONS}
    found = {}
    for r in predictions:
        key = (r['id'], r['condition'])
        if key not in keys or key in found:
            raise ValueError('Unexpected or duplicate example/condition')
        lp = np.asarray(r['log_probs'], dtype=float)
        if lp.shape != (2,) or not np.isfinite(lp).all():
            raise ValueError('Two finite native G/H conditional log probabilities required')
        if abs(float(np.logaddexp.reduce(lp))) > 1e-5:
            raise ValueError('Probabilities must normalize over G/H only')
        found[key] = lp
    if set(found) != keys:
        raise ValueError('Incomplete fixed evaluation; no rows may be dropped')
    return {c: np.stack([found[(r['id'], c)] for r in gold]) for c in CONDITIONS}


def score(predictions):
    raw = COHORT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != COHORT_SHA:
        raise ValueError('Frozen cohort changed')
    gold = [json.loads(line) for line in raw.splitlines()]
    assert len(gold) == len({r['id'] for r in gold}) == 98
    assert all(r['split'] == 'test' for r in gold)
    logs = validate_predictions(gold, predictions)
    y = np.array([r['label'] for r in gold])
    groups = np.array([r['group_id'] for r in gold])
    names = sorted(set(groups))
    assert len(names) == 7
    seed = int.from_bytes(hashlib.sha256(b'videonorms_secondary_bootstrap_v1|20261120').digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    # Reuse identical resamples across every condition for paired comparisons.
    samples = [np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(names, len(names))])
               for _ in range(2000)]
    result = {'cohort_sha256': COHORT_SHA, 'rows': 98, 'source_groups': 7,
              'bootstrap_replicates': 2000, 'bootstrap_seed': seed,
              'inference_scope': 'secondary; few-source-group intervals descriptive',
              'conditions': {}, 'paired_nll_differences': {}}
    for c, lp in logs.items():
        m = metrics(y, lp)
        nll_draws = [metrics(y[idx], lp[idx])['binary_nll'] for idx in samples]
        m['nll_source_bootstrap_ci95'] = np.percentile(nll_draws, [2.5,97.5]).tolist()
        m['language_strata'] = {}
        for language in ('en', 'zh'):
            idx = np.array([i for i,r in enumerate(gold) if r['input']['language'] == language])
            m['language_strata'][language] = dict(metrics(y[idx], lp[idx]), rows=len(idx),
                groups=len(set(groups[idx])), uncertainty='descriptive; no stratum CI')
        result['conditions'][c] = m
    for control in CONDITIONS[1:]:
        diff = -logs['visual_text'][np.arange(len(y)), y] + logs[control][np.arange(len(y)), y]
        result['paired_nll_differences']['visual_text_minus_'+control] = {
            'mean': float(diff.mean()), 'ci95': np.percentile([diff[idx].mean() for idx in samples], [2.5,97.5]).tolist()}
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('predictions', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = score([json.loads(line) for line in args.predictions.read_text().splitlines()])
    args.output.write_text(json.dumps(result, indent=2)+'\n')
