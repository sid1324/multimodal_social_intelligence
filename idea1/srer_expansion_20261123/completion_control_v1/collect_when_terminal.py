"""Collect one existing app after verified termination. Never starts GPU work."""
import datetime, hashlib, json, os, subprocess, time, traceback
from pathlib import Path
from build_resume_manifest import terminal_receipt
P=Path(__file__).resolve().parent
CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal']
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def call(args):return subprocess.run(CLI+args,text=True,capture_output=True,timeout=180)
def main():
 root=P/'terminal_collection1';root.mkdir(exist_ok=False)
 save(root/'owner.json',{'pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_launch_allowed':False})
 for _ in range(180):
  try:
   result=call(['app','list','--json'])
   if result.returncode:raise RuntimeError(result.stderr[-2000:])
   apps=json.loads(result.stdout);save(root/'latest_apps.json',apps)
   terminal_receipt(apps)
  except Exception as e:
   save(root/'last_poll.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'terminal_not_verified':str(e)})
   time.sleep(60);continue
  save(root/'terminal_apps.json',apps)
  break
 else:raise TimeoutError('No terminal receipt within collection observation window; no restart')
 dest=root/'download';dest.mkdir()
 r=call(['volume','get','srer-attention32-20261126','/completion_control_v1/outputs',str(dest)])
 save(root/'download_receipt.json',{'returncode':r.returncode,'stdout':r.stdout[-2000:],'stderr':r.stderr[-2000:]})
 if r.returncode:raise RuntimeError('Output download incomplete; preserve partials')
 snapshot=dest/'outputs'
 if not snapshot.is_dir():raise RuntimeError('Unexpected download layout; preserve and inspect')
 receipts={}
 for name in ['run_receipt.json','pipeline_receipt.json','B1_exit.json','H-T_exit.json','H-R_exit.json']:
  r=call(['volume','get','srer-attention32-20261126','/completion_control_v1/'+name,str(root/name)])
  receipts[name]={'returncode':r.returncode,'stderr':r.stderr[-1000:]}
 save(root/'remote_receipt_downloads.json',receipts)
 hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(snapshot.rglob('*')) if f.is_file()}
 save(root/'download_hashes.json',hashes)
 save(root/'COLLECTED.json',{'files':len(hashes),'scope':'Local downloaded snapshot only; scientific admission and any recovery still require separate validation','gpu_launched':False})
 print('COLLECTED',len(hashes),flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  if (P/'terminal_collection1').exists():save(P/'terminal_collection1/collector_failure.json',{'traceback':traceback.format_exc()})
  raise
