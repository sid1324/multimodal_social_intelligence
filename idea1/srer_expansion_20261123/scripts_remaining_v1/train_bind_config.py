"""Bind real receipts to a fresh job-local port copy; never invent acceptance.

Call after copying runtime_port into a per-job temporary directory. The accepted
pins are copied byte-for-byte; the shared runtime_port is never modified here.
"""
import argparse
import json
from pathlib import Path
import shutil
from train_contract import sha, source_digest, validate

ROOT = Path(__file__).resolve().parents[1]


def accepted_pins_path(summary_path):
    summary_path=Path(summary_path)
    summary=json.loads(summary_path.read_text())
    path=summary_path.parent/'runtime_pins.json'
    if sha(path)!=summary.get('port_pins_sha256') or json.loads(path.read_text())!=summary.get('port_pins'):
        raise ValueError('Saved accepted pins differ from embedded native summary pins')
    return path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--native-summary',required=True,type=Path)
    ap.add_argument('--input-acceptance',required=True,type=Path)
    ap.add_argument('--profile',type=Path)
    ap.add_argument('--completed-exports',type=Path)
    ap.add_argument('--port-root',required=True,type=Path)
    ap.add_argument('--output-root',required=True,type=Path)
    ap.add_argument('--config',required=True,type=Path)
    ap.add_argument('--arm',required=True,choices=('B1','H-T','H-R'))
    ap.add_argument('--mode',required=True,choices=('profile','train','export'))
    ap.add_argument('--wall-seconds',required=True,type=int)
    ap.add_argument('--planned-arms',nargs='+',default=['B1','H-T'])
    args=ap.parse_args()
    if args.config.exists():raise ValueError('Refusing to overwrite launch configuration')
    if args.port_root.resolve()==(ROOT/'runtime_port').resolve():
        raise ValueError('Use a fresh job-local port copy, not the shared port root')
    config=json.loads((ROOT/'audit/train_launch_template.json').read_text())
    summary=json.loads(args.native_summary.read_text())
    accepted_pins=accepted_pins_path(args.native_summary)
    pins_path=args.port_root/'configs/runtime_pins.json'
    pins_path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(accepted_pins,pins_path)
    config.update(port_root=str(args.port_root.resolve()),port_pins_sha256=sha(pins_path),
        port_source_sha256=source_digest(args.port_root),training_runner_sha256=sha(ROOT/'scripts/train_matched.py'),
        native_acceptance={'path':str(args.native_summary.resolve()),'sha256':sha(args.native_summary)},
        input_acceptance={'path':str(args.input_acceptance.resolve()),'sha256':sha(args.input_acceptance)},
        measured_profile=None if args.profile is None else {'path':str(args.profile.resolve()),'sha256':sha(args.profile)},
        output_root=str(args.output_root.resolve()))
    config.pop('port_review',None)
    config['budget'].update(wall_seconds=args.wall_seconds,planned_arms=args.planned_arms)
    if args.completed_exports is not None:
        config['budget']['completed_exports_receipt']={'path':str(args.completed_exports.resolve()),'sha256':sha(args.completed_exports)}
    validate(config,ROOT,args.arm,require_profile=args.mode!='profile',require_training_budget=args.mode=='train')
    args.config.parent.mkdir(parents=True,exist_ok=True)
    args.config.write_text(json.dumps(config,indent=2)+'\n')
    print(json.dumps({'status':'bound_real_evidence','config':str(args.config.resolve()),'sha256':sha(args.config),
                      'mode':args.mode,'arm':args.arm}))


if __name__=='__main__':main()
