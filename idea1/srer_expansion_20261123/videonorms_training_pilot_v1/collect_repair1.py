"""Bounded local collector; never launches or retries scientific compute."""
from pathlib import Path
import subprocess,json,time,hashlib,tarfile,sys
P=Path(__file__).resolve().parent;CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal'];APP='ap-8Le5SzerCqgthUORHeEcJM';REMOTE='/videonorms_training_pilot_v1';VOLUME='srer-attention32-20261126'
(P/'collector_repair1.lock').mkdir()
def call(args,timeout=120):return subprocess.run(CLI+args,text=True,capture_output=True,timeout=timeout)
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for b in iter(lambda:stream.read(8388608),b''):h.update(b)
 return h.hexdigest()
start=time.monotonic();receipt=None
while time.monotonic()-start<5700:
 got=call(['volume','get',VOLUME,REMOTE+'/run_receipt.json','-'])
 if got.returncode==0:
  try:receipt=json.JSONDecoder().raw_decode(got.stdout.lstrip())[0]
  except json.JSONDecodeError:receipt=None
  if receipt and receipt.get('status') in ['complete','failed']:break
 time.sleep(45)
if receipt is None:
 (P/'collector_incomplete.json').write_text(json.dumps({'reason':'No terminal receipt within bounded collection window','GPU_timeout_independent':True}));sys.exit(2)
(P/'remote_terminal_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
folder=P/'collected';folder.mkdir(exist_ok=False)
got=call(['volume','get',VOLUME,REMOTE+'/',str(folder)],timeout=900)
(P/'download.log').write_text(got.stdout+got.stderr)
if got.returncode:raise RuntimeError('Artifact download failed; no result claim')
root=folder/'videonorms_training_pilot_v1'
if (root/'outputs').exists():(root/'outputs').rename(P/'results')
files={str(f.relative_to(P)):sha(f) for name in ['collected','results'] if (P/name).exists() for f in (P/name).rglob('*') if f.is_file()}
(P/'artifact_hashes.json').write_text(json.dumps(files,indent=2)+'\n')
analysis=None
if receipt['status']=='complete':
 freeze=json.loads((P/'analysis_freeze.json').read_text());assert sha(P/'analyze.py')==freeze['analyzer_sha256']
 result=subprocess.run([sys.executable,str(P/'analyze.py')],capture_output=True,text=True)
 (P/'analysis.log').write_text(result.stdout+result.stderr);analysis=result.returncode==0
# Preserve complete and failed artifacts alike before scoped closure.
with tarfile.open(P/'completed_attempt.tar.gz','w:gz') as tar:
 for name in ['results','collected','artifact_hashes.json','remote_terminal_receipt.json','analysis.json','analysis.log','analysis_freeze.json','preflight.json','cost_bound.json']:
  if (P/name).exists():tar.add(P/name,arcname=name)
apps=call(['app','list','--json']);state=next((a for a in json.loads(apps.stdout) if a['app_id']==APP),None) if apps.returncode==0 else None
if state and state['state']!='stopped':
 closure=call(['app','stop',APP]);(P/'scoped_stop.log').write_text(closure.stdout+closure.stderr)
 time.sleep(5);apps=call(['app','list','--json']);state=next((a for a in json.loads(apps.stdout) if a['app_id']==APP),None) if apps.returncode==0 else None
(P/'terminal_app.json').write_text(json.dumps(state,indent=2)+'\n')
report={'terminal_receipt':receipt,'scientific_analysis_passed':analysis,'archive_sha256':sha(P/'completed_attempt.tar.gz'),'app_state':state,'all_outputs_hashed':True}
(P/'COMPLETE.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
