import json,subprocess,sys,time,hashlib
from pathlib import Path
S=Path(__file__).resolve().parents[1];O=S/'ego_source_disjoint_v1';batch=sys.argv[1];start=time.monotonic();N=len(next(b['ids'] for b in json.loads((O/'batch_plan.json').read_text())['batches'] if b['batch']==batch))
D=O/'batches'/batch
for arm in ['B1','H-T','H-R']:
 remaining=3300-(time.monotonic()-start)
 if remaining<600:raise ValueError('Insufficient job time; preserve partials')
 c=json.loads((D/(arm+'.json')).read_text());cmd=[sys.executable,'-u',str(S/'scripts/evaluate_ego_disjoint.py')]
 for k,v in c.items():cmd.extend(['--'+k.replace('_','-'),str(v)])
 cmd.extend(['--max-seconds',str(int(min(1000,remaining-60)))])
 print('START_ARM',arm,flush=True);p=subprocess.run(cmd,timeout=min(1060,remaining));(D/(arm+'_exit.json')).write_text(json.dumps({'exit_code':p.returncode,'command':cmd})+'\n')
 if p.returncode:raise RuntimeError('Arm failed '+arm)
 pr=json.loads((Path(c['output'])/'progress.json').read_text())
 if pr['status']!='complete' or pr['completed']!=N:raise RuntimeError('Incomplete arm '+arm)
 print('COMPLETE_ARM',arm,N,flush=True)
(D/'COMPLETE').write_text('All3arms complete '+str(N)+'\n')
