"""Collect all six completed Ego cells; recompute scores from hashed predictions.

Writes analysis input only. Source-group provenance is explicitly provisional;
this collector cannot establish the remaining metadata join or publication GO.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.data.egonormia import load_final_data_1853
from grounded_norm_sft.metrics.ego import score_arm
from score_h1 import COHORT_PATH, COHORT_SHA256, SEEDS, ARMS, validate_production_cohort

NCSA_PROFILE = '4b394086d93a14d298991edcfca5eafb00adb63ac24b60189f3e4403c366b5fc'
COLAB_PROFILE = 'f257f6d4b9b04ef502f03723389f1e1d6c858e0c864ba32ad3a84561ac4df3f4'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_json(path):
    digest = path.with_name(path.name+'.sha256').read_text().split()[0]
    if sha(path) != digest:
        raise ValueError(f'Hash mismatch: {path}')
    return json.loads(path.read_text())


def validate_seed43_profiles():
    profiles = []
    for name, digest in (('h1-profile-24295629.json', NCSA_PROFILE),
                         ('h1-profile-colab-a100-v1.json', COLAB_PROFILE)):
        path = ROOT/'audit'/name
        if sha(path) != digest:
            raise ValueError('Declared evaluation profile changed')
        profile = copy.deepcopy(json.loads(path.read_text()))
        profile['hardware'].pop('driver')
        profile['prospective_pins']['runtime_gates_open'].pop('gpu_driver')
        profiles.append({k: profile[k] for k in ('hardware', 'environment', 'prospective_pins')})
    if profiles[0] != profiles[1]:
        raise ValueError('Fallback permits only the declared between-pair driver difference')


def cell_path(runs_root, arm, seed, seed43_colab=False, seed29_colab=False):
    prefix = 'colab' if ((seed43_colab or seed29_colab) and seed == 43) or (seed29_colab and seed == 29) else 'delta'
    return runs_root/f'{prefix}_ego_{arm}_{seed}_v1'


def match_runtime(identity, seed, reference, seed43_colab=False, seed29_colab=False):
    keys = ['protocol', 'cohort', 'cohort_sha256', 'media_sha256', 'script_sha256']
    if seed43_colab or seed29_colab:
        expected = COLAB_PROFILE if seed == 43 or (seed29_colab and seed == 29) else NCSA_PROFILE
        if seed not in SEEDS or identity['profile_sha256'] != expected:
            raise ValueError('Profile violates the fixed seed/runtime assignment')
    else:
        keys.append('profile_sha256')
    shared = {k: identity[k] for k in keys}
    if reference is not None and shared != reference:
        raise ValueError('Evaluation media, runtime profile, or code differs across matched cells')
    return shared


def load_cell(path, arm, seed, ids):
    manifest = verified_json(path/'manifest.json')
    identity = verified_json(path/'identity.json')
    if manifest['identity'] != identity:
        raise ValueError('Manifest identity differs from run identity')
    if (manifest['complete'] is not True or manifest['predicted'] != 400 or
            manifest['failed'] != 0 or manifest['decode_failed'] or manifest['cohort_ids'] != ids):
        raise ValueError('Complete fixed400 with no missing/excluded rows required')
    expected = dict(protocol='h1_ego_local_v1',cohort='full400',cohort_sha256=COHORT_SHA256,
                    arm=arm,seed=seed)
    if any(identity.get(k) != v for k,v in expected.items()):
        raise ValueError('Wrong experiment/cohort/arm/seed identity')
    if not identity.get('checkpoint_sha256') or not identity.get('training_receipt_sha256'):
        raise ValueError('Missing final adapter provenance')
    for name in ('predictions','failures'):
        if sha(path/f'{name}.jsonl') != manifest[f'{name}_sha256']:
            raise ValueError(f'{name} changed after finalization')
    if (path/'failures.jsonl').read_text().strip():
        raise ValueError('Failure records contradict complete zero-failure manifest')
    rows = [json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
    if len(rows) != 400 or [r['id'] for r in rows] != ids:
        raise ValueError('Predictions must preserve fixed cohort order')
    return identity, rows


def collect(runs_root, seed43_colab=False, seed29_colab=False):
    if seed29_colab:
        policy = json.loads((ROOT/'audit/ego_seed29_colab_policy.json').read_text())
        if policy['status'] != 'activated' or policy['policy'] != 'ego_seed29_43_colab_fixed_pairs_v1':
            raise ValueError('Seed29 fallback has not passed its activation gates')
    if seed43_colab or seed29_colab:
        validate_seed43_profiles()
    if sha(COHORT_PATH) != COHORT_SHA256:
        raise ValueError('Frozen cohort changed')
    ids = json.loads(COHORT_PATH.read_text())['ids']
    gold = load_final_data_1853(ROOT.parent/'analysis1_verified/data/egonormia/final_data.json',verify_pin=True)['items']
    result = dict(ids=ids,groups={key:key.split('_')[0] for key in ids},runs=[],receipts=[],
        group_provenance='Author generation-code convention verified (audit/ego_group_source_provenance.json); exact original-metadata join unresolved.',
        group_provenance_status='provisional_not_final_publication_gate',
        runtime_policy=('ego_seed29_43_colab_fixed_pairs_v1' if seed29_colab else 'ego_seed43_colab_fixed_pair_v1' if seed43_colab else 'single_profile_all_six'),
        runtime_scope=('Conditional on three seed/runtime pairs; no driver-invariance claim.'
                       if seed43_colab or seed29_colab else 'One evaluation profile across all six cells.'))
    reference = None
    for seed in SEEDS:
        for arm in ARMS:
            path = cell_path(runs_root, arm, seed, seed43_colab, seed29_colab)
            identity, rows = load_cell(path,arm,seed,ids)
            reference = match_runtime(identity, seed, reference, seed43_colab, seed29_colab)
            scored = score_arm(gold,rows,ids,arm)
            result['runs'].append(dict(arm=arm,seed=seed,per_item=scored['per_item'],summary=scored['summary']))
            result['receipts'].append(dict(arm=arm,seed=seed,identity=identity,
                                          manifest_sha256=sha(path/'manifest.json')))
    validate_production_cohort(result)
    return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed43-colab', action='store_true', help='Explicit fixed-pair fallback policy; never arbitrary mixed profiles')
    ap.add_argument('--seed29-43-colab', action='store_true', help='Explicit gated seed29/43 Colab pairs; seed17 remains NCSA')
    args=ap.parse_args()
    if args.seed43_colab and args.seed29_43_colab:
        ap.error('Choose exactly one runtime fallback policy')
    result=collect(args.runs_root, args.seed43_colab, args.seed29_43_colab)
    if args.output.exists():
        raise ValueError('Preserve existing result collection; use a new output path')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
