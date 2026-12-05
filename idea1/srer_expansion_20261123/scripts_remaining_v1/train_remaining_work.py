"""Prospective budget deduction from independently reverified completed exports."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from train_contract import artifact, sha


def verified_completed(config, root, current_arm, pins):
    spec=config['budget'].get('completed_exports_receipt')
    if spec is None:return set()
    _,receipt=artifact(spec,root)
    if receipt.get('schema')!='srer_verified_completed_exports_v1':
        raise ValueError('Unrecognized completion receipt')
    evaluator=Path(root)/'scripts/transfer_evaluate.py'
    if receipt.get('verifier_sha256')!=sha(evaluator) or receipt.get('accounting_sha256')!=sha(__file__):
        raise ValueError('Completion verification implementation changed')
    if receipt.get('matched_profile_sha256')!=config['measured_profile']['sha256']:
        raise ValueError('Completed exports belong to another matched profile')
    rows=receipt.get('completed',[])
    arms=[row['arm'] for row in rows]
    planned=config['budget']['planned_arms']
    if arms!=planned[:len(arms)] or len(arms)>planned.index(current_arm):
        raise ValueError('Only completed preceding arms may be deducted; current arm charged in full')
    port=Path(config['port_root'])
    if not port.is_absolute():port=Path(root)/port
    sys.path.insert(0,str(port/'src'))
    from transfer_evaluate import validate_export
    output=Path(config['output_root'])
    if not output.is_absolute():output=Path(root)/output
    for row in rows:
        run=(output/row['arm']).resolve()
        adapter=(output/'exports'/row['arm']).resolve()
        if Path(row['training_run']).resolve()!=run or Path(row['adapter_dir']).resolve()!=adapter:
            raise ValueError('Completed export is outside this matched run')
        report,_,identity=validate_export(SimpleNamespace(training_run=run,adapter_dir=adapter,
            arm=row['arm'],export_sha256=row['export_sha256']),pins)
        expected={'port_source_sha256':config['port_source_sha256'],
            'port_pins_sha256':config['port_pins_sha256'],
            'native_acceptance_sha256':config['native_acceptance']['sha256'],
            'input_acceptance_sha256':config['input_acceptance']['sha256'],
            'matched_profile_sha256':config['measured_profile']['sha256'],
            'operator_plan_sha256':config['operator_plan']['sha256']}
        if any(identity['protocol'].get(key)!=value for key,value in expected.items()):
            raise ValueError('Completed export belongs to another source/input/hardware/protocol tier')
        if report['identity']['run_identity_sha256']!=row['run_identity_sha256']:
            raise ValueError('Completed training identity changed')
    return set(arms)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--completed-arms',nargs='+',required=True)
    ap.add_argument('--next-arm',required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    config=json.loads(args.config.read_text())
    output=Path(config['output_root'])
    if not output.is_absolute():output=root/output
    rows=[]
    for arm in args.completed_arms:
        adapter=output/'exports'/arm
        report=adapter/'export_report.json'
        data=json.loads(report.read_text())
        rows.append({'arm':arm,'training_run':str((output/arm).resolve()),
            'adapter_dir':str(adapter.resolve()),'export_sha256':sha(report),
            'run_identity_sha256':data['identity']['run_identity_sha256']})
    receipt={'schema':'srer_verified_completed_exports_v1','completed':rows,
        'matched_profile_sha256':config['measured_profile']['sha256'],
        'verifier_sha256':sha(root/'scripts/transfer_evaluate.py'),'accounting_sha256':sha(__file__)}
    # Verify before publishing; private candidate retains failures without a passed claim.
    candidate=args.output.with_suffix(args.output.suffix+'.candidate')
    with candidate.open('x') as handle:json.dump(receipt,handle,indent=2)
    config['budget']['completed_exports_receipt']={'path':str(candidate.resolve()),'sha256':sha(candidate)}
    port=Path(config['port_root'])
    if not port.is_absolute():port=root/port
    verified_completed(config,root,args.next_arm,json.loads((port/'configs/runtime_pins.json').read_text()))
    with args.output.open('x') as handle:json.dump(receipt,handle,indent=2)
    print(json.dumps({'path':str(args.output.resolve()),'sha256':sha(args.output)}))


if __name__=='__main__':main()
