"""Exclusive six-cell frozen evaluation queue; no cohort or model changes."""
import json,sys,os,time
from pathlib import Path
from types import SimpleNamespace
from train_aws_continue import run_command,put,remaining
from transfer_evaluate import validate_export,sha
ROOT=Path(__file__).resolve().parents[1]
def main():
    old=ROOT/'runs/aws_continuation_attempt3';recovery=ROOT/'runs/aws_hr_recovery1'
    assert json.loads((recovery/'COMPLETE.json').read_text())['status']=='H-R_train_export_complete'
    for arm,folder in [('B1',old),('H-T',old),('H-R',recovery)]:
        for mode in ['train','export']:
            r=json.loads((folder/(mode+'_'+arm+'.exit.json')).read_text());assert r['returncode']==0 and not r['timed_out']
    out=ROOT/'runs/transfer_aws_queue1';out.mkdir(exist_ok=False)
    put(out/'owner.json',{'pid':os.getpid(),'start_unix':time.time()})
    try:
        plan=json.loads((ROOT/'audit/transfer_aws_launch_configs.json').read_text())
        port=old/'port_train_B1';sys.path.insert(0,str(port/'src'))
        pins=json.loads((port/'configs/runtime_pins.json').read_text());verified={}
        for arm in ['B1','H-T','H-R']:
            adapter=old/'matched/exports'/arm;h=sha(adapter/'export_report.json')
            report,_,identity=validate_export(SimpleNamespace(adapter_dir=adapter,training_run=old/'matched'/arm,arm=arm,export_sha256=h),pins)
            verified[arm]={'export_sha256':h,'run_identity':report['identity']['run_identity_sha256']}
        put(out/'all_exports_verified.json',verified)
        for index,cell in enumerate(plan['cells']):
            budget=min(1800,int(remaining()-300)) if cell['dataset']=='videonorms' else int((remaining()-300)/(len(plan['cells'])-index))
            assert budget>=300,'No evaluation budget remains'
            cmd=cell['argv'];cmd[cmd.index('PENDING_VERIFIED_EXPORT_REPORT_SHA256')]=verified[cell['arm']]['export_sha256'];cmd[cmd.index('PENDING_MEASURED_CELL_BUDGET')]=str(budget)
            label=cell['dataset']+'_'+cell['arm'];run_command(cmd,label,out,budget+30)
            progress=json.loads((Path(cmd[cmd.index('--output')+1])/'progress.json').read_text())
            put(out/(label+'.completion.json'),progress)
            if progress['status']!='complete' or progress['completed']!=cell['expected_items']:raise RuntimeError('Fixed cell incomplete: '+label)
        put(out/'COMPLETE.json',{'status':'six_frozen_cells_complete'})
    except BaseException as e:
        put(out/'FAILED.json',{'error_type':type(e).__name__,'error':str(e)});raise
if __name__=='__main__':main()
