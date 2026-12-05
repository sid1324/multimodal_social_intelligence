"""Descriptive source-only controls, with complete fixed400 cells required."""
import argparse
import json
from pathlib import Path

from collect_h1_results import ROOT, sha, verified_json, load_final_data_1853, score_arm
from score_h1 import COHORT_PATH, COHORT_SHA256

ARMS = ('normbank_only', 'normlens_only', 'videonorms_only')
TIERS = {'seed17': (17,), 'three-seed': (17, 29, 43)}


def load_source_cell(path, arm, seed, ids):
    if arm not in ARMS or seed not in TIERS['three-seed']:
        raise ValueError('Unknown source arm or seed')
    manifest = verified_json(path/'manifest.json')
    identity = verified_json(path/'identity.json')
    if manifest['identity'] != identity:
        raise ValueError('Manifest identity differs from run identity')
    if (manifest['complete'] is not True or manifest['predicted'] != 400 or
            manifest['failed'] != 0 or manifest['decode_failed'] or manifest['cohort_ids'] != ids):
        raise ValueError('Complete fixed400 with no missing/excluded rows required')
    expected = dict(protocol='h1_source_ego_local_v1', cohort='full400',
                    cohort_sha256=COHORT_SHA256, arm=arm, seed=seed)
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError('Wrong source experiment/cohort/arm/seed identity')
    if not identity.get('checkpoint_sha256') or not identity.get('training_receipt_sha256'):
        raise ValueError('Missing final source adapter provenance')
    for name in ('predictions', 'failures'):
        if sha(path/f'{name}.jsonl') != manifest[f'{name}_sha256']:
            raise ValueError('Finalized predictions/failures changed')
    rows = [json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
    if len(rows) != 400 or [r['id'] for r in rows] != ids:
        raise ValueError('Complete ordered predictions required')
    if (path/'failures.jsonl').read_text().strip():
        raise ValueError('Failure records cannot be hidden by manifest count')
    return identity, rows


def collect(runs_root, tier):
    seeds = TIERS[tier]
    if sha(COHORT_PATH) != COHORT_SHA256:
        raise ValueError('Frozen cohort changed')
    ids = json.loads(COHORT_PATH.read_text())['ids']
    if len(ids) != 400:
        raise ValueError('Full400 required')
    gold = load_final_data_1853(ROOT.parent/'analysis1_verified/data/egonormia/final_data.json', verify_pin=True)['items']
    runs, receipts, reference = [], [], None
    for seed in seeds:
        for arm in ARMS:
            path = runs_root/f'delta_ego_{arm}_{seed}_v1'
            identity, rows = load_source_cell(path, arm, seed, ids)
            shared = {k: identity[k] for k in ('protocol', 'cohort', 'cohort_sha256',
                                               'media_sha256', 'profile_sha256', 'script_sha256',
                                               'source_contract_sha256')}
            if reference is not None and reference != shared:
                raise ValueError('Source-control evaluation media/runtime/code must match')
            reference = shared
            scored = score_arm(gold, rows, ids, arm)
            runs.append(dict(arm=arm, seed=seed, summary=scored['summary'], per_item=scored['per_item']))
            receipts.append(dict(arm=arm, seed=seed, identity=identity,
                                 manifest_sha256=sha(path/'manifest.json')))
    return dict(schema='h1_source_controls_descriptive_v1', tier=tier, seeds=list(seeds),
                ids=ids, cohort_sha256=COHORT_SHA256, runs=runs, receipts=receipts,
                collector_sha256=sha(Path(__file__)),
                interpretation='Descriptive source-only controls. Within-source exposures match the curriculum; total training budgets differ. Seed17-only is exploratory. No primary significance or publication decision is computed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--tier', choices=TIERS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve prior result collection; use a new output path')
    result = collect(args.runs_root, args.tier)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2)+'\n')
