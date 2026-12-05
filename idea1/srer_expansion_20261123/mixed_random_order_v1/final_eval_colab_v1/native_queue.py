"""Bounded native evaluation; snapshots are artifacts, never efficacy summaries."""
from pathlib import Path
import json,time,subprocess,threading,tarfile,hashlib,io
R=Path('/content/srer-matched-v1');E=R/'evaluation';Q=R/'native_queue1';Q.mkdir(exist_ok=False)
assert json.loads((R/'PROFILE_EXIT.json').read_text())['returncode']==0
assert (R/'vllm2_EXIT.json').exists() and (R/'cache2_EXIT.json').exists()
guard=json.loads((R/'validation_stop_guard.json').read_text());deadline=guard['installed_unix']+guard['max_seconds']-300
assert deadline-time.time()>120
(Q/'admission.json').write_text(json.dumps({'deadline_unix':deadline,'mode':'native unchanged fullfivepermutation','cohort918':True,'partial_resume_preserved':True,'full_pair_estimated_hours':49,'Modal_spending':0}))
stop=threading.Event()
def snapshot():
 files=[p for p in E.glob('results_*/*.json') if p.is_file()]+[p for p in Q.glob('*.json') if p.is_file()]
 records={str(p.relative_to(R)):p.read_bytes() for p in files}
 tmp=R/'native_snapshot.tar.gz.tmp'
 with tarfile.open(tmp,'w:gz') as tar:
  for name,data in records.items():
   info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
  data=json.dumps({'time':time.time(),'sha256':{n:hashlib.sha256(b).hexdigest() for n,b in records.items()}}).encode();info=tarfile.TarInfo('SNAPSHOT_MANIFEST.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
 tmp.replace(R/'native_snapshot.tar.gz')
def backup_loop():
 while not stop.wait(60):snapshot()
thread=threading.Thread(target=backup_loop,daemon=True);thread.start()
try:
 for arm in ['baseline','random']:
  seconds=int(deadline-time.time())
  if seconds<60:break
  with (Q/(arm+'.log')).open('w') as log:
   try:
    p=subprocess.run([str(R/'runtime/bin/python'),str(E/'worker.py'),'--arm',arm],stdout=log,stderr=subprocess.STDOUT,timeout=seconds)
    receipt={'arm':arm,'exit_code':p.returncode,'time':time.time()}
   except subprocess.TimeoutExpired:receipt={'arm':arm,'state':'bounded_partial_timeout','time':time.time()}
  (Q/(arm+'_EXIT.json')).write_text(json.dumps(receipt));snapshot()
  if receipt.get('exit_code')!=0:break
finally:
 stop.set();thread.join();snapshot();(Q/'CONTROLLER_FINISHED.json').write_text(json.dumps({'time':time.time()}));snapshot()
