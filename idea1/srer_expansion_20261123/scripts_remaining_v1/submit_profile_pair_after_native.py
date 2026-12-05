"""Bounded handoff to disposable matched profiles, never scientific training."""
import json,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
JOB='24439997'
receipt=ROOT/'audit/profile_pair_submission.json'
lock=ROOT/'audit/profile_pair_submission.lock'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 if receipt.exists():raise RuntimeError('Existing submission receipt; do not duplicate')
 lock.mkdir()
 end=time.monotonic()+4*3600
 while time.monotonic()<end:
  q=subprocess.run(['sacct','-j',JOB,'-n','-X','-P','--format=JobID,State,ExitCode'],check=True,capture_output=True,text=True)
  states=[s.split('|') for s in q.stdout.splitlines() if s]
  state=next((s[1:3] for s in states if s[0]==JOB),None)
  if state and state[0] not in ('PENDING','RUNNING','COMPLETING'):
   if state!=['COMPLETED','0:0']:raise RuntimeError('Native check did not complete: '+str(state))
   break
  time.sleep(20)
 else:raise RuntimeError('Bounded native wait expired')
 summary_path=ROOT/('runs/native_acceptance_a10040_'+JOB+'/summary.json')
 summary=json.loads(summary_path.read_text())
 assert summary['status']=='native_checks_completed_review_required_before_training'
 def evidence(spec):
  p=Path(spec['path'])
  if not p.is_absolute():p=ROOT.parent/p if p.parts[0]==ROOT.name else ROOT/p
  assert sha(p)==spec['sha256']
  return json.loads(p.read_text())
 native=evidence(summary['native_acceptance'])
 assert native['fixture_mode'] is False and native['evidence_kind']=='real_9b_native_training_acceptance'
 expected={'native_inventory_alignment','source_algebra','prefix_isolation','endpoint_gradients','checkpointing_sequential_equivalence','same_environment_resume','native_disabled_repeats','bf16_native_reference'}
 assert set(native['checks'])==expected
 for name,check in native['checks'].items():
  assert check['exit_code']==0
  data=evidence(check['evidence']);assert data['fixture_mode'] is False and data['check']==name
 inputs=ROOT/'audit/input_acceptance_24439952.json'
 data=json.loads(inputs.read_text());assert data['status']=='passed' and data['input_contract_sha256']=='5062734aeaa6f38359b5017587473f72a3d146ba24a426e443dd4e80ff5aebcb'
 receipt.write_text(json.dumps({'status':'submission_in_progress_do_not_duplicate','native_job':JOB})+'\n')
 q=subprocess.run(['sbatch','--parsable',str(ROOT/'jobs/delta_profile_pair.sbatch'),str(summary_path),str(inputs)],text=True,capture_output=True)
 job=q.stdout.strip().split(';')[0]
 result={'status':'submitted' if q.returncode==0 and job.isdigit() else 'failed_or_ambiguous','job_id':job if job.isdigit() else None,'stdout':q.stdout,'stderr':q.stderr,'native_job':JOB,'scientific_training':False,'scope':'B1 and H-T disposable completeupdate/memory/dev profiles'}
 receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  (ROOT/'audit/profile_pair_handoff_failure.json').write_text(json.dumps({'error_type':type(e).__name__,'error':str(e)},indent=2)+'\n')
  raise
