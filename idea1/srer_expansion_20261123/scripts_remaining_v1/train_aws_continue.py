"""Single-owner AWS continuation. No provisioning, spending, or assumed receipts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from train_contract import check_native, sha, source_digest, validate
from train_merge_profiles import merge

ROOT = Path(__file__).resolve().parents[1]
STOP = datetime.fromisoformat('2026-11-24T16:18:58+00:00')
ARMS = ['B1', 'H-T', 'H-R']


def remaining():
    return (STOP-datetime.now(timezone.utc)).total_seconds()


def put(path, value):
    with path.open('x') as handle:
        json.dump(value,handle,indent=2)
        handle.flush()
        os.fsync(handle.fileno())


def measured_seconds(profile):
    return sum(1.25*(261*m['max_update_seconds'] +
        (3 if arm=='B1' else 4)*m['full_dev_seconds'] + m['load_seconds'])
        for arm,m in profile['arms'].items())


def run_command(command, label, folder, seconds):
    seconds=min(seconds,remaining()-120)
    if seconds<30:
        raise RuntimeError('Insufficient AWS lifetime for '+label)
    put(folder/(label+'.command.json'),{'command':command,'timeout_seconds':seconds,
        'start_utc':datetime.now(timezone.utc).isoformat()})
    with (folder/(label+'.log')).open('x') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
            cwd=ROOT.parent,start_new_session=True)
        expired=False
        try:
            code=process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            expired=True
            os.killpg(process.pid,signal.SIGTERM)
            try:code=process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                code=process.wait()
    put(folder/(label+'.exit.json'),{'returncode':code,'timed_out':expired,
        'end_utc':datetime.now(timezone.utc).isoformat()})
    if expired or code:
        raise RuntimeError(f'{label} failed: returncode={code}, timeout={expired}')


def make_config(args, folder, native, inputs, arm, mode, profile=None):
    label=mode+'_'+arm
    port=folder/('port_'+label)
    shutil.copytree(args.accepted_port,port)
    bound=folder/(label+'.bound.json')
    final=folder/(label+'.json')
    wall=int(min(7200 if mode=='profile' else remaining()-10800 if mode=='train' else 1800,
                 remaining()-180))
    if wall<300:raise RuntimeError('No bounded time for '+label)
    command=[sys.executable,str(ROOT/'scripts/train_bind_config.py'),
        '--native-summary',str(native),'--input-acceptance',str(inputs),
        '--port-root',str(port),'--output-root',str(folder/'matched'),
        '--config',str(bound),'--arm',arm,'--mode',mode,'--wall-seconds',str(wall),
        '--planned-arms',*ARMS]
    if profile:command += ['--profile',str(profile)]
    if getattr(args,'completed_exports',None):command += ['--completed-exports',str(args.completed_exports)]
    run_command(command,'bind_'+label,folder,600)
    config=json.loads(bound.read_text())
    # Tighten the original unchanged validator to actual purchased compute life.
    config['deadline_utc']=STOP.isoformat()
    for key in ['model_dir','processor_dir','decoder_receipt']:
        path=Path(config[key]);config[key]=str((ROOT/path).resolve()) if not path.is_absolute() else str(path)
    for key,value in config['data'].items():
        path=Path(value);config['data'][key]=str((ROOT/path).resolve()) if not path.is_absolute() else str(path)
    for key in ['train_cache','dev_cache','operator_plan']:
        path=Path(config[key]['path']);config[key]['path']=str((ROOT/path).resolve()) if not path.is_absolute() else str(path)
    for key in ['diagnostic','original_potency','user_approval']:
        path=Path(config['training_amendment'][key]['path'])
        config['training_amendment'][key]['path']=str((ROOT/path).resolve()) if not path.is_absolute() else str(path)
    validate(config,ROOT,arm,require_profile=mode!='profile',require_training_budget=mode=='train')
    put(final,config)
    return final,wall


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--native-summary',type=Path,required=True)
    ap.add_argument('--accepted-port',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--native-wait-seconds',type=int,default=7200)
    args=ap.parse_args()
    args.native_summary=args.native_summary.resolve()
    args.accepted_port=args.accepted_port.resolve()
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)  # durable exclusive owner; no implicit retries
    put(folder/'owner.json',{'pid':os.getpid(),'automatic_stop':STOP.isoformat(),
        'scientific_training':False,'native_summary':str(args.native_summary)})
    try:
        end=time.monotonic()+min(args.native_wait_seconds,remaining()-10800)
        while time.monotonic()<end:
            if args.native_summary.exists():
                native=json.loads(args.native_summary.read_text())
                if native.get('status')=='failed':
                    raise RuntimeError('AWS native acceptance failed; see '+str(args.native_summary))
                if native.get('status')=='native_checks_completed_review_required_before_training':break
            time.sleep(20)
        else:raise RuntimeError('Bounded native acceptance wait expired')
        check_native({'port_root':str(args.accepted_port),
            'port_pins_sha256':sha(args.accepted_port/'configs/runtime_pins.json'),
            'port_source_sha256':source_digest(args.accepted_port),
            'native_acceptance':{'path':str(args.native_summary),'sha256':sha(args.native_summary)}},ROOT)
        inputs=folder/'input_acceptance.json'
        run_command([sys.executable,str(ROOT/'scripts/input_acceptance.py'),
            '--port-root',str(args.accepted_port),'--output',str(inputs)],'full_inputs',folder,1800)
        if json.loads(inputs.read_text()).get('status')!='passed':
            raise RuntimeError('Full AWS input acceptance did not pass')
        profiles=[]
        for arm in ARMS:
            config,wall=make_config(args,folder,args.native_summary,inputs,arm,'profile')
            run_command([sys.executable,'-u',str(ROOT/'scripts/train_matched.py'),
                '--config',str(config),'--arm',arm,'--mode','profile'], 'profile_'+arm,folder,wall+60)
            candidates=list((folder/'matched/profiles').glob(arm+'_*/profile.json'))
            if len(candidates)!=1:raise RuntimeError('Ambiguous or missing profile: '+arm)
            profiles.append(candidates[0])
        merged=merge(profiles)
        profile=folder/'matched_profile.json'
        put(profile,merged)
        projected=measured_seconds(merged)
        budget={'training_seconds_with_margin':projected,'reserve_seconds':10800,
            'remaining_compute_seconds':remaining(),'automatic_stop':STOP.isoformat()}
        put(folder/'compute_budget.json',budget)
        if projected+10800>remaining()-180:
            raise RuntimeError('Measured three-arm training plus evaluation reserve exceeds AWS lifetime')
        args.completed_exports=None
        for arm in ARMS:
            config,wall=make_config(args,folder,args.native_summary,inputs,arm,'train',profile)
            run_command([sys.executable,'-u',str(ROOT/'scripts/train_matched.py'),
                '--config',str(config),'--arm',arm,'--mode','train'],'train_'+arm,folder,wall+60)
            # No successful exit is treated as complete training without original selected-checkpoint checks.
            # Export independently enforces all261 updates, three epochs and original dev selection.
            config,wall=make_config(args,folder,args.native_summary,inputs,arm,'export',profile)
            run_command([sys.executable,'-u',str(ROOT/'scripts/train_matched.py'),
                '--config',str(config),'--arm',arm,'--mode','export'],'export_'+arm,folder,wall+60)
            index=ARMS.index(arm)
            if index+1<len(ARMS):
                completion=folder/('completed_through_'+arm+'.json')
                run_command([sys.executable,str(ROOT/'scripts/train_remaining_work.py'),
                    '--config',str(config),'--completed-arms',*ARMS[:index+1],
                    '--next-arm',ARMS[index+1],'--output',str(completion)],
                    'verify_completed_'+arm,folder,600)
                args.completed_exports=completion
        put(folder/'COMPLETE.json',{'status':'three_arms_trained_and_exported',
            'matched_profile_sha256':sha(profile),'transfer_evaluation_complete':False,
            'remaining_compute_seconds':remaining()})
    except Exception as exc:
        put(folder/'FAILED.json',{'status':'failed_or_incomplete','error_type':type(exc).__name__,
            'error':str(exc),'remaining_compute_seconds':remaining()})
        raise


if __name__=='__main__':main()
