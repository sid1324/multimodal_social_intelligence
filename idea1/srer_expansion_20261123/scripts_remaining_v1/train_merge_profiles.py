"""Join completed disposable arm profiles; no timings are guessed or fabricated."""
import argparse
import json
from pathlib import Path
from train_contract import sha


def merge(paths):
    arms, common, provenance = {}, None, {}
    fields = ('port_source_sha256','port_pins_sha256','input_acceptance_sha256','input_contract_sha256','training_runner_sha256')
    for path in paths:
        data = json.loads(Path(path).read_text())
        if data.get('status') != 'passed_disposable_arm_profile' or data.get('scientific_trained_artifact') is not False:
            raise ValueError('Only completed disposable profiles may be merged')
        if data.get('complete_updates',0)<2 or data.get('worst_window_passed') is not True:
            raise ValueError('Actual complete-update and longest-input measurements required')
        identity = {k:data[k] for k in fields}
        if common is not None and identity != common:
            raise ValueError('Profiles differ in hardware/software/input identity')
        common = identity
        arm = data['arm']
        if arm in arms or arm not in ('B1','H-T','H-R'):
            raise ValueError('Duplicate/unknown profile arm')
        arms[arm] = data
        provenance[arm] = {'path':str(Path(path).resolve()),'sha256':sha(path)}
    if not {'B1','H-T'}.issubset(arms):
        raise ValueError('Matched B1 and H-T profiles required')
    if len({a['adapter_init_sha256'] for a in arms.values()}) != 1:
        raise ValueError('Initialization differs across arm profiles')
    return {'status':'passed_matched_complete_updates_and_worst_window', **common,
            'arms':arms, 'profile_artifacts':provenance, 'scientific_trained_artifact':False}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--profiles',required=True,nargs='+',type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    if args.output.exists():raise ValueError('Refusing to overwrite a profile receipt')
    result=merge(args.profiles)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
