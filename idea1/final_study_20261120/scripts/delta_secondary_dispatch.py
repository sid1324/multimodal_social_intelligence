"""Fixed secondary controls; no inference without native acceptance and final adapter."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
TASK_ROOT=ROOT.parent
CELLS=[('base',None),('curriculum',17),('mixture',17),('curriculum',29),
       ('mixture',29),('curriculum',43),('mixture',43)]
STOP=datetime(2026,11,23,0,34,tzinfo=timezone.utc).timestamp()


def main():
    arm,seed=CELLS[int(sys.argv[1])]
    profile=ROOT/'audit/h1-profile-24295629.json'
    if json.loads(profile.read_text())['status']!='passed_forward_backward_only':
        raise SystemExit('Missing native GPU profile')
    acceptance=ROOT/'audit/retention_eval_input_check.json'
    if not acceptance.exists() or json.loads(acceptance.read_text())['accepted']!=2291:
        raise SystemExit('Retention input acceptance not ready; no inference')
    base=ROOT/'runs/delta_videonorms_base_v1/run.json'
    if not base.exists() or json.loads(base.read_text())['status']!='complete':
        raise SystemExit('Base secondary GPU validation not complete; no inference')
    adapter=None
    if seed is not None:
        for snapshot in sorted((TASK_ROOT/'colab_checkpoints').iterdir(),reverse=True):
            run=snapshot/f'final_study_20261120/runs/colab_h1_{arm}_seed{seed}'
            if not (snapshot/'COMPLETE').exists() or not (run/'run.json').exists() or not (run/'checkpoint.pt').exists():
                continue
            r=json.loads((run/'run.json').read_text())
            if r['status']=='complete' and r['next_update']==750:
                adapter=run;break
        if adapter is None:raise SystemExit('No complete backed-up final adapter; no inference')
    start=time.monotonic()
    tasks=['retention'] if seed is None else ['videonorms','retention']
    work_limit=3300 if seed is None else 6900
    for task in tasks:
        remaining=int(min(STOP-time.time(),work_limit-(time.monotonic()-start)))
        if remaining<600:raise SystemExit('Evaluation time bound; preserve incomplete cells')
        output=ROOT/f'runs/delta_{task}_{arm}_{seed}_v1'
        command=[sys.executable,str(ROOT/f'scripts/evaluate_{task}.py'),
                 '--model-dir',str(TASK_ROOT/'models/qwen35-9b'),'--profile',str(profile),
                 '--output',str(output),'--max-seconds',str(remaining)]
        if adapter:command+=['--adapter-run',str(adapter)]
        print(json.dumps({'arm':arm,'seed':seed,'task':task,'command':command}),flush=True)
        subprocess.run([command[0],str(ROOT/'scripts/eval_scheduler_entry.py'),
                        *command[1:]],check=True)
        if json.loads((output/'run.json').read_text())['status']!='complete':
            raise SystemExit('Incomplete secondary evaluation preserved; stop cell')


if __name__=='__main__':main()
