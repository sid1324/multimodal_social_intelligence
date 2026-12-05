"""Single-owner scheduler for verified one-hour training/export waves."""
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from paired_parallel_run_v2 import S, O, sha, save, validate_plan, remaining_budget, job_state, ACTIVE


def main():
    O.mkdir(parents=True, exist_ok=True)
    (O/'controller.lock').mkdir()
    save(O/'controller_owner.json', {'pid':__import__('os').getpid(), 'script_sha256':sha(__file__)})
    while True:
        state = job_state('24516940')
        if state is not None and state[1] not in ACTIVE:
            if state[1:3] != ['COMPLETED','0:0']:
                raise ValueError('Required two-node profiles failed: '+repr(state))
            break
        if datetime.now(timezone.utc).isoformat() >= '2026-11-25T13:00:00+00:00':
            raise ValueError('Profiling did not finish within preparation window')
        time.sleep(20)
    subprocess.run(['python3',str(S/'scripts/paired_parallel_prepare_v2.py')],check=True)
    plan = validate_plan(json.loads((O/'plan.json').read_text()))
    predecessors = {}
    for wave in range(12):
        if datetime.now(timezone.utc) >= datetime.fromisoformat(plan['inference_cutoff_utc']):
            raise ValueError('Fixed GPU cutoff reached')
        budget = remaining_budget(plan)
        save(O/'controller_budget_latest.json',budget)
        tasks = []
        for role in plan['roles']:
            state = budget['states'][role['name']]
            if state.get('exported'):
                continue
            task = {'role':role['name'], 'mode':'export' if state['selected'] else 'train'}
            if state['exists']:
                task['predecessor'] = predecessors[role['name']]
            tasks.append(task)
        if not tasks:
            save(O/'TRAINING_COMPLETE.json',{'status':'all_four_roles_trained_selected_exported_verified',
                'plan_sha256':sha(O/'plan.json'),'evaluation_status':'not_started_by_this_controller'})
            return
        if not budget['fits']:
            raise ValueError('Remaining measured comparison and reporting reserve no longer fit')
        wave_path = O/'waves'/('%02d.json'%wave)
        if wave_path.exists():
            raise ValueError('Refusing duplicate wave')
        save(wave_path,{'tasks':tasks,'plan_sha256':sha(O/'plan.json'),'budget':budget})
        command=['sbatch','--parsable','--nodes=1','--ntasks='+str(len(tasks)),'--ntasks-per-node='+str(len(tasks)), '--gpus-per-node='+str(len(tasks)),
            str(O/'wave.sbatch'),str(wave_path)]
        result=subprocess.run(command,capture_output=True,text=True)
        save(O/'waves'/('%02d_submission.json'%wave),{'command':command,'returncode':result.returncode,
            'stdout':result.stdout,'stderr':result.stderr})
        if result.returncode:
            raise ValueError('Wave submission failed; no blind retry')
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise ValueError('Ambiguous submission receipt')
        save(O/'active_wave.json',{'wave':wave,'job':job,'tasks':tasks})
        print(json.dumps({'event':'wave_submitted','job':job,'tasks':tasks}),flush=True)
        while True:
            state=job_state(job)
            if state is not None and state[1] not in ACTIVE:
                break
            if (state is not None and state[1] == 'PENDING' and
                    datetime.now(timezone.utc) >= datetime.fromisoformat(plan['inference_cutoff_utc'])):
                subprocess.run(['scancel',job],check=True)
            time.sleep(20)
        save(O/'waves'/('%02d_terminal.json'%wave),{'job':job,'state':state})
        if state[1:3] != ['COMPLETED','0:0']:
            raise ValueError('Wave failed; preserve checkpoints and inspect before recovery: '+repr(state))
        for task in tasks:
            receipt=O/'attempts'/(task['role']+'_'+job+'_'+task['mode']+'.json')
            data=json.loads(receipt.read_text())
            if data['plan_sha256'] != sha(O/'plan.json') or data['result']['status'] not in ('paused','complete'):
                raise ValueError('Unexpected terminal role result')
            if task['mode']=='train':
                predecessors[task['role']]=job
        save(O/'predecessors.json',predecessors)
    raise ValueError('Bounded allocation count exhausted')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        save(O/'CONTROLLER_FAILED.json',{'type':type(exc).__name__,'error':str(exc),
            'utc':datetime.now(timezone.utc).isoformat()})
        raise
