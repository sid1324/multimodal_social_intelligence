import json,hashlib,time,subprocess,os
from pathlib import Path
W=Path('/scratch/bjuv/ssingh40/mml_final_20261120');O=W/'srer_expansion_20261123/replication_normlens_v1';os.chdir(W)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=O/'submission.lock'
try:lock.mkdir()
except FileExistsError:raise SystemExit('Existing submission owner; refusing duplicate')
(O/'handoff_owner.json').write_text(json.dumps({'pid':os.getpid(),'started_unix':time.time()}))
try:
 end=time.monotonic()+1200
 while True:
  marker=O/'checkpoint_archives/COMPLETE';pins=O/'accepted_port/configs/runtime_pins.json'
  if marker.exists() and pins.exists() and sha(pins)=='6a7208e5c5210bde4e6a853d76e55645675ec63134ce4d8290d755d03d5149ff':break
  if time.monotonic()>=end:raise TimeoutError('Stage not complete; no GPU submitted')
  time.sleep(10)
 if json.loads(marker.read_text())!=json.loads((O/'archive_manifest.json').read_text()):raise ValueError('Stage manifest mismatch')
 receipt=json.loads((O/'ncsa_preparation_receipt.json').read_text())
 for path,digest in receipt['files'].items():
  p=W/path
  if p.name=='normlens_preflight.sbatch':p=O/p.name
  if sha(p)!=digest:raise ValueError('Prepared script/config changed '+str(p))
 summary=json.loads((W/'srer_expansion_20261123/runs/native_acceptance_a10040_24439997/summary.json').read_text())
 actual={str(p.relative_to(O/'accepted_port')):sha(p) for p in (O/'accepted_port/src').rglob('*.py')}
 if actual!=summary['source_sha256']:raise ValueError('Scientific source changed')
 (O/'submission_intent.json').write_text(json.dumps({'time_unix':time.time(),'purpose':'four-item development preflight only'}))
 result=subprocess.run(['sbatch','--parsable',str(O/'normlens_preflight.sbatch')],text=True,capture_output=True)
 (O/'submission_receipt.json').write_text(json.dumps({'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'time_unix':time.time()},indent=2)+'\n')
 if result.returncode:raise RuntimeError('Submission rejected; inspect receipt')
 print('SUBMITTED',result.stdout.strip(),flush=True)
except Exception as e:
 (O/'handoff_failure.json').write_text(json.dumps({'error':repr(e),'time_unix':time.time()}));raise
