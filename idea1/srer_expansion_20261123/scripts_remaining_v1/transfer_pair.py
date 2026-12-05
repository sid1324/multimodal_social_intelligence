"""Admit only matched completed SRER pairs before source-cluster inference."""
import argparse
import hashlib
import json
from pathlib import Path
from transfer_statistics import compare
from transfer_score import score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def admit_lock(lock, dataset, baseline_arm, inputs_sha, gold_sha):
    expected = [['videonorms', 'B1'], ['videonorms', 'H-R'],
                ['egonormia', 'B1'], ['egonormia', 'H-R']]
    if lock.get('primary_tests') != expected or lock.get('family_size') != 4:
        raise ValueError('Four-test confirmatory family must remain fixed')
    if [dataset, baseline_arm] not in expected:
        raise ValueError('Unregistered primary contrast')
    cohort = lock['cohorts'][dataset]
    if (cohort['files']['inputs']['sha256'] != inputs_sha or
            cohort['files']['gold']['sha256'] != gold_sha):
        raise ValueError('Inputs/gold differ from prospective cohort amendment')
    return cohort


def admit(baseline, target, baseline_arm='B1'):
    if baseline.get('arm')!=baseline_arm or target.get('arm')!='H-T':
        raise ValueError('Wrong paired arms')
    fields=('dataset','seed','inputs_sha256','acceptance_sha256','code_sha256','source_sha256','matched_training')
    for field in fields:
        if field not in baseline or field not in target or baseline[field]!=target[field]:
            raise ValueError('Unmatched comparison field: '+field)
    required={'port_pins_sha256','port_source_sha256','native_acceptance_sha256',
              'input_acceptance_sha256','input_contract_sha256','matched_profile_sha256',
              'operator_plan_sha256','checkpoint_reduction','adapter_init'}
    if set(baseline['matched_training'])!=required or any(v is None for v in baseline['matched_training'].values()):
        raise ValueError('Incomplete training tier/initialization match')
    if baseline['seed']!=17:
        raise ValueError('Only the registered single seed17 comparison is admitted')
    return {k:baseline[k] for k in fields}


def load_run(root):
    identity=json.loads((root/'identity.json').read_text())
    progress=json.loads((root/'progress.json').read_text())
    path=root/'predictions.jsonl'
    if progress['status']!='complete' or progress['completed']!=progress['expected'] or sha(path)!=progress['predictions_sha256']:
        raise ValueError('Run is incomplete or predictions changed')
    rows=[json.loads(s) for s in path.read_text().splitlines() if s]
    if len(rows)!=progress['expected'] or any(r.get('identity_sha256')!=sha(root/'identity.json') for r in rows):
        raise ValueError('Prediction rows are not bound to completed run identity')
    return identity,rows


def main():
    ap=argparse.ArgumentParser()
    for arg in ('baseline','target','inputs','gold','protocol-lock','output'):
        ap.add_argument('--'+arg,required=True,type=Path)
    ap.add_argument('--gold-sha256',required=True)
    ap.add_argument('--protocol-lock-sha256',required=True)
    ap.add_argument('--baseline-arm',default='B1',choices=['B1','H-R'])
    args=ap.parse_args()
    if args.output.exists(): raise ValueError('Refusing to overwrite paired analysis')
    bi,b=load_run(args.baseline)
    ti,t=load_run(args.target)
    matched=admit(bi,ti,args.baseline_arm)
    if sha(args.protocol_lock)!=args.protocol_lock_sha256:
        raise ValueError('Protocol amendment hash changed')
    lock=json.loads(args.protocol_lock.read_text())
    registered=admit_lock(lock,bi['dataset'],args.baseline_arm,sha(args.inputs),sha(args.gold))
    if sha(args.inputs)!=matched['inputs_sha256'] or sha(args.gold)!=args.gold_sha256:
        raise ValueError('Frozen input/gold contract changed')
    inputs=[json.loads(s) for s in args.inputs.read_text().splitlines() if s]
    gold=[json.loads(s) for s in args.gold.read_text().splitlines() if s]
    groups={r['id']:r['group_id'] for r in inputs}
    if len(inputs)!=registered['items'] or len(set(groups.values()))!=registered['source_groups']:
        raise ValueError('Registered cohort size/source count changed')
    if len(groups)!=len(inputs) or set(groups)!={r['id'] for r in gold} or any(groups[r['id']]!=r['group_id'] for r in gold):
        raise ValueError('Gold source groups differ from frozen inference cohort')
    bs=score(bi['dataset'],gold,b)
    ts=score(ti['dataset'],gold,t)
    cohort=[{'id':r['id'],'group_id':r['group_id']} for r in gold]
    result=compare(cohort,ts,bs)
    result.update(matched_pair_admission=matched,baseline_arm=args.baseline_arm,target_arm='H-T',
                  primary_contrast=True, protocol_lock_sha256=sha(args.protocol_lock),
                  improvement_direction='negative' if bi['dataset']=='videonorms' else 'positive',
                  inference_scope='source-sampling uncertainty conditional on fixed seed17 checkpoints',
                  gold_sha256=sha(args.gold),baseline_predictions_sha256=sha(args.baseline/'predictions.jsonl'),
                  target_predictions_sha256=sha(args.target/'predictions.jsonl'),pair_script_sha256=sha(__file__))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
