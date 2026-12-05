"""Single owner; only complete four-role training admits the fixed evaluations."""
import json,subprocess,time
from datetime import datetime,timezone
from paired_parallel_run_v2 import S,O,sha,save,job_state,ACTIVE,validate_plan,remaining_budget
from paired_eval_role import E,cells,verified_cell

def main():
 (E/'controller.lock').mkdir();save(E/'controller_owner.json',{'pid':__import__('os').getpid(),'script_sha256':sha(__file__)})
 protocol=json.loads((E/'protocol.json').read_text());cutoff=datetime.fromisoformat(protocol['cutoff_utc'])
 while not (O/'TRAINING_COMPLETE.json').exists():
  if (O/'CONTROLLER_FAILED.json').exists():raise ValueError('Training controller failed; inspect before evaluation')
  if datetime.now(timezone.utc)>=cutoff:raise ValueError('Cutoff reached before all training completed')
  time.sleep(30)
 plan=validate_plan(json.loads((O/'plan.json').read_text()))
 if not all(x.get('exported') for x in remaining_budget(plan)['states'].values()):raise ValueError('Four verified exports missing')
 for wave in range(8):
  roles=[r['name'] for r in plan['roles'] if not all(verified_cell(E/'runs'/r['name']/name,n) for name,_,_,n in cells())]
  if not roles:
   save(E/'INFERENCE_COMPLETE.json',{'status':'all44fixed_cells_complete','protocol_sha256':sha(E/'protocol.json'),'plan_sha256':sha(O/'plan.json')});return
  if (cutoff-datetime.now(timezone.utc)).total_seconds()<420:raise ValueError('Fixed inference cutoff reached; preserve incomplete cells')
  path=E/'waves'/('%02d.json'%wave)
  if path.exists():raise ValueError('Duplicate evaluation wave')
  save(path,{'roles':roles,'protocol_sha256':sha(E/'protocol.json')})
  command=['sbatch','--parsable','--nodes=1','--ntasks='+str(len(roles)),'--ntasks-per-node='+str(len(roles)),'--gpus-per-node='+str(len(roles)),str(E/'wave.sbatch'),str(path)]
  r=subprocess.run(command,capture_output=True,text=True);save(E/'waves'/('%02d_submission.json'%wave),{'command':command,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
  if r.returncode:raise ValueError('Submission failed; no blind retry')
  job=r.stdout.strip().split(';')[0]
  if not job.isdigit():raise ValueError('Ambiguous job receipt')
  save(E/'active_wave.json',{'job':job,'roles':roles,'wave':wave});print(json.dumps({'submitted':job,'roles':roles}),flush=True)
  while True:
   state=job_state(job)
   if state and state[1] not in ACTIVE:break
   if state and state[1]=='PENDING' and datetime.now(timezone.utc)>=cutoff:subprocess.run(['scancel',job],check=True)
   time.sleep(20)
  save(E/'waves'/('%02d_terminal.json'%wave),{'job':job,'state':state})
  if state[1:3]!=['COMPLETED','0:0']:raise ValueError('Evaluation failed; preserve and inspect before recovery')
 raise ValueError('Bounded evaluation allocations exhausted')
if __name__=='__main__':
 try:main()
 except Exception as e:
  save(E/'CONTROLLER_FAILED.json',{'type':type(e).__name__,'error':str(e),'utc':datetime.now(timezone.utc).isoformat()});raise
