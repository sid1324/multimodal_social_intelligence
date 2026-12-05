"""One fixed evaluation lane; child evaluators preserve native inference semantics."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from paired_parallel_run_v2 import S,O,sha,save,validate_plan,remaining_budget
E=O/'evaluation'

def cells():
 return [('NormLens','normlens',S/'replication_normlens_v1/inputs.json',291),('VideoNorms','videonorms',S/'data/transfer_videonorms542_inputs.jsonl',542)]+[(f'Ego_{i:02d}','egonormia',S/f'ego_source_disjoint_v1/batches/{i:02d}/inputs.jsonl',32 if i==0 else 98 if i==8 else 128) for i in range(9)]

def verified_cell(root,n):
 p=root/'progress.json'
 if not p.exists():return False
 d=json.loads(p.read_text())
 if d['status']!='complete':return False
 if d['completed']!=n or d['expected']!=n or sha(root/'predictions.jsonl')!=d['predictions_sha256']:raise ValueError('Invalid completed cell')
 return True

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--role',required=True);ap.add_argument('--port',required=True);ap.add_argument('--seconds',type=int,required=True);a=ap.parse_args()
 lock=json.loads((E/'implementation.json').read_text())
 for p,h in lock['files'].items():
  if sha(S.parent/p)!=h:raise ValueError('Frozen evaluator changed: '+p)
 plan=validate_plan(json.loads((O/'plan.json').read_text()));role=next(r for r in plan['roles'] if r['name']==a.role)
 status=remaining_budget(plan)
 if not all(x.get('exported') for x in status['states'].values()):raise ValueError('All four deep-verified exports required before evaluation')
 protocol=json.loads((E/'protocol.json').read_text());end=min(time.monotonic()+a.seconds,time.monotonic()+datetime.fromisoformat(protocol['cutoff_utc']).timestamp()-time.time())
 training=O/'runs'/a.role/role['arm'];adapter=O/'runs'/a.role/'exports'/role['arm'];native=Path(plan['native_summary'])
 common=dict(code_root=str(Path(a.port)),model_dir=str(S.parent/'models/qwen35-9b'),processor_dir=str(S.parent/'final_study_20261120/data/processor'),acceptance_summary=str(native),acceptance_sha256=sha(native),adapter_dir=str(adapter),training_run=str(training),original_training_run=str(training),export_sha256=sha(adapter/'export_report.json'),arm=role['arm'])
 for name,dataset,inp,n in cells():
  out=E/'runs'/a.role/name
  if verified_cell(out,n):continue
  seconds=int(end-time.monotonic())
  if seconds<360:print(json.dumps({'status':'paused','role':a.role,'next_cell':name}));return
  if protocol['inputs'][str(inp.relative_to(S.parent))]!=sha(inp):raise ValueError('Input hash changed')
  if dataset=='normlens':
   config=dict(common,inputs=str(inp),inputs_sha256=sha(inp),output=str(out),max_seconds=min(seconds,3300),validation_module_sha256=sha(S/'scripts/replication_validation.py'))
   cfg=E/'configs'/(a.role+'_NormLens.json');save(cfg,config)
   command=[sys.executable,str(S/'scripts/evaluate_paired_normlens.py'),'--config',str(cfg)]
  else:
   config=dict(common,inputs=str(inp),inputs_sha256=sha(inp),output=str(out),max_seconds=min(seconds,3300),dataset=dataset,cohort_sha256=sha(S/'ego_source_disjoint_v1/cohort.json'),validator_sha256=sha(S/'scripts/replication_validation.py'))
   command=[sys.executable,str(S/'scripts/evaluate_paired_transfer.py')]
   for k,v in config.items():command+=['--'+k.replace('_','-'),str(v)]
  subprocess.run(command,check=True,timeout=seconds+30)
  if not verified_cell(out,n):print(json.dumps({'status':'paused','role':a.role,'partial_cell':name}));return
 save(E/'role_COMPLETE'/(a.role+'.json'),{'role':a.role,'plan_sha256':sha(O/'plan.json'),'protocol_sha256':sha(E/'protocol.json'),'cells':{name:sha(E/'runs'/a.role/name/'predictions.jsonl') for name,_,_,_ in cells()}})
 print(json.dumps({'status':'complete','role':a.role}))
if __name__=='__main__':main()
