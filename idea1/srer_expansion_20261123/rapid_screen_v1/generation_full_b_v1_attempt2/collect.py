"""Local collection/analysis only: never launches GPU work or retries inference."""
import json,time,subprocess,hashlib,sys
from pathlib import Path
F=Path(__file__).resolve().parent;R=F.parent;APP=json.loads((F/'launch_receipt.json').read_text())['app_id']
CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal'];VOL='srer-attention32-20261126'
(F/'collector.lock').mkdir();deadline=time.monotonic()+4200
receipt=F/'remote_pipeline_receipt.json'
while time.monotonic()<deadline:
 p=subprocess.run(CLI+['volume','get',VOL,'srer_generation_full_b_v1_attempt2/B1_receipt.json',str(receipt),'--force'],capture_output=True,text=True,timeout=60)
 if p.returncode==0:break
 time.sleep(30)
else:
 (F/'collector_timeout.json').write_text(json.dumps({'status':'collection_timeout','gpu_functions_have_independent1200second_timeouts':True}));raise SystemExit(2)
records=[json.loads(receipt.read_text())]
p=subprocess.run(CLI+['volume','get',VOL,'srer_generation_full_b_v1_attempt2/outputs',str(F/'download'),'--force'],capture_output=True,text=True,timeout=240)
(F/'download.log').write_text(p.stdout+p.stderr)
if p.returncode:raise RuntimeError('Archive download failed; remote volume preserved')
root=F/'download/outputs'
if not root.exists():root=F/'download'
files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob('*') if f.is_file()}
(F/'download_hashes.json').write_text(json.dumps(files,indent=2)+'\n')
for arm in ['B1']:
 folder=root/arm
 if any(x['arm']==arm and x['status']=='complete' for x in records):
  assert (folder/'COMPLETE').read_text().strip()==hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest()
(F/'ARCHIVE_COMPLETE.json').write_text(json.dumps({'files':len(files),'receipts':records,'sha256_manifest':hashlib.sha256((F/'download_hashes.json').read_bytes()).hexdigest()},indent=2))
if all(x['status']=='complete' for x in records):
 p=subprocess.run([sys.executable,str(F/'analyze.py'),'--cache',str(root)],capture_output=True,text=True,timeout=120)
 (F/'analysis.log').write_text(p.stdout+p.stderr)
 (F/'analysis_exit.json').write_text(json.dumps({'exit_code':p.returncode}))
# All bounded workers have returned. Stop only this study app; preserve volume and failures.
p=subprocess.run(CLI+['app','stop',APP],capture_output=True,text=True,timeout=60)
(F/'stop_receipt.json').write_text(json.dumps({'app_id':APP,'return_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr},indent=2))
p=subprocess.run(CLI+['app','list','--json'],capture_output=True,text=True,timeout=60)
(F/'terminal_app_list.json').write_text(p.stdout)
print('Collection complete; see full_stage analysis and stop receipts',flush=True)
