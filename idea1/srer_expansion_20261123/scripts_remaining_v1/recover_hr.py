"""One exclusive H-R continuation after terminal budget-only controller rejection."""
import json,os,shutil,sys
from pathlib import Path
from train_contract import validate,sha
from train_aws_continue import run_command,put,remaining,STOP
ROOT=Path(__file__).resolve().parents[1]
old=ROOT/'runs/aws_continuation_attempt3'
folder=ROOT/'runs/aws_hr_recovery1'
def main():
    failure=json.loads((old/'FAILED.json').read_text())
    assert failure['error']=='Complete matched training plus evaluation/report reserve does not fit deadline'
    assert not (old/'matched/H-R').exists(), 'H-R already has scientific artifacts'
    folder.mkdir(exist_ok=False)
    put(folder/'owner.json',{'pid':os.getpid(),'prior_failure':str(old/'FAILED.json'),'automatic_stop':STOP.isoformat()})
    try:
        config=json.loads((old/'train_H-R.bound.json').read_text())
        receipt=old/'completed_before_HR_recovery.json'
        config['budget']['completed_exports_receipt']={'path':str(receipt),'sha256':sha(receipt)}
        port=folder/'port_H-R'
        shutil.copytree(ROOT/'aws_native_attempt3/runtime_port',port)
        config['port_root']=str(port)
        config['deadline_utc']=STOP.isoformat()
        wall=int(remaining()-10800-180)
        assert wall>300
        config['budget']['wall_seconds']=wall
        for key in ['model_dir','processor_dir','decoder_receipt']:
            p=Path(config[key]);config[key]=str((ROOT/p).resolve()) if not p.is_absolute() else str(p)
        for key,value in config['data'].items():
            p=Path(value);config['data'][key]=str((ROOT/p).resolve()) if not p.is_absolute() else str(p)
        for key in ['train_cache','dev_cache','operator_plan']:
            p=Path(config[key]['path']);config[key]['path']=str((ROOT/p).resolve()) if not p.is_absolute() else str(p)
        for key in ['diagnostic','original_potency','user_approval']:
            p=Path(config['training_amendment'][key]['path']);config['training_amendment'][key]['path']=str((ROOT/p).resolve()) if not p.is_absolute() else str(p)
        assert sha(ROOT/'scripts/train_matched.py')==sha(Path(__file__).parent/'train_matched.py')
        validate(config,ROOT,'H-R',require_profile=True,require_training_budget=True)
        cfg=folder/'train_H-R.json';put(cfg,config)
        runner=Path(__file__).parent/'train_matched.py'
        run_command([sys.executable,'-u',str(runner),'--config',str(cfg),'--arm','H-R','--mode','train'],'train_H-R',folder,wall+60)
        run_command([sys.executable,'-u',str(runner),'--config',str(cfg),'--arm','H-R','--mode','export'],'export_H-R',folder,1800)
        put(folder/'COMPLETE.json',{'status':'H-R_train_export_complete','transfer_evaluation_complete':False})
    except BaseException as e:
        put(folder/'FAILED.json',{'error_type':type(e).__name__,'error':str(e)})
        raise
if __name__=='__main__':main()
