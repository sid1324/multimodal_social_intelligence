"""Local-only archive/analysis/stop collector; never submits or retries inference."""
import json,time,subprocess,hashlib,sys
from pathlib import Path
F=Path(__file__).resolve().parent;APP=json.loads((F/'launch_receipt.json').read_text())['app_id'];CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal'];VOL='srer-attention32-20261126'
(F/'collector.lock').mkdir();deadline=time.monotonic()+2000;receipt=F/'remote_pipeline_receipt.json'
while time.monotonic()<deadline:
 p=subprocess.run(CLI+['volume','get',VOL,'srer_generation_parallel_recovery_v1/pipeline_receipt.json',str(receipt),'--force'],capture_output=True,text=True,timeout=60)
 if p.returncode==0:break
 time.sleep(20)
else:raise SystemExit('Collection timeout; remote workers retain independent hard1300second bounds')
records=json.loads(receipt.read_text());assert len(records)==1
p=subprocess.run(CLI+['volume','get',VOL,'srer_generation_parallel_recovery_v1/outputs',str(F/'download'),'--force'],capture_output=True,text=True,timeout=300)
(F/'download.log').write_text(p.stdout+p.stderr)
if p.returncode:raise RuntimeError('Download failed; remote artifacts preserved')
root=F/'download';files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()};(F/'download_hashes.json').write_text(json.dumps(files,indent=2))
(F/'ARCHIVE_COMPLETE.json').write_text(json.dumps({'receipts':records,'files':len(files),'manifest_sha256':hashlib.sha256((F/'download_hashes.json').read_bytes()).hexdigest()}))
if all(r['status']=='complete' for r in records):
 p=subprocess.run([sys.executable,str(F/'merge.py')],capture_output=True,text=True,timeout=180);(F/'merge.log').write_text(p.stdout+p.stderr);(F/'merge_exit.json').write_text(json.dumps({'exit_code':p.returncode}))
p=subprocess.run(CLI+['app','stop',APP,'--yes'],capture_output=True,text=True,timeout=60);(F/'stop_receipt.json').write_text(json.dumps({'app_id':APP,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}))
p=subprocess.run(CLI+['app','list','--json'],capture_output=True,text=True,timeout=60);(F/'terminal_app_list.json').write_text(p.stdout)
