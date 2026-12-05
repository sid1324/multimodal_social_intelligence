"""Read/collect only. Does not submit, retry, or alter any GPU job."""
from pathlib import Path
import subprocess,json,time,hashlib,tarfile,sys
F=Path(__file__).resolve().parent;REMOTE='/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/rapid_screen_v1/ncsa_generation_audit_v1';HOST='ssingh40@login.delta.ncsa.illinois.edu';SSH=['ssh','-S','/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes','-o','ConnectTimeout=8',HOST]
(F/'collector.lock').mkdir();deadline=time.monotonic()+12*3600
while time.monotonic()<deadline:
 cmd="python3 -c 'from pathlib import Path; p=Path(\""+REMOTE+"\"); print(sum((p/\"outputs\"/str(k)/\"COMPLETE\").exists() for k in range(10)))'"
 p=subprocess.run(SSH+[cmd],capture_output=True,text=True,timeout=30)
 (F/'collection_progress.json').write_text(json.dumps({'utc_epoch':time.time(),'returncode':p.returncode,'completed_cells':p.stdout.strip(),'error':p.stderr[-2000:]}))
 if p.returncode==0 and p.stdout.strip()=='10':break
 time.sleep(60)
else:
 (F/'collector_timeout.json').write_text(json.dumps({'status':'collection_timeout','not_evidence_of_job_failure':True}));raise SystemExit(2)
cmd='cd '+REMOTE+' && tar -czf complete_outputs.tar.gz outputs && sha256sum complete_outputs.tar.gz'
p=subprocess.run(SSH+[cmd],capture_output=True,text=True,timeout=300);assert p.returncode==0,p.stderr;digest=p.stdout.split()[0];target=F/'complete_outputs.tar.gz'
p=subprocess.run(['scp','-o','ControlPath=/tmp/mml-delta-fnyaa02a/control','-o','BatchMode=yes',HOST+':'+REMOTE+'/complete_outputs.tar.gz',str(target)],capture_output=True,text=True,timeout=600);assert p.returncode==0,p.stderr
assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
D=F/'download';D.mkdir(exist_ok=True)
with tarfile.open(target) as t:
 for m in t.getmembers():
  assert not m.issym() and not m.islnk() and (D/m.name).resolve().is_relative_to(D.resolve())
 t.extractall(D)
(F/'ARCHIVE_COMPLETE.json').write_text(json.dumps({'sha256':digest,'remote_sha256_verified':True,'cells':10},indent=2))
p=subprocess.run([sys.executable,str(F/'analyze.py'),'--cache',str(D/'outputs')],capture_output=True,text=True,timeout=180);(F/'analysis.log').write_text(p.stdout+p.stderr);(F/'analysis_exit.json').write_text(json.dumps({'exit_code':p.returncode}));print('NCSA archive and analysis collected',flush=True)
