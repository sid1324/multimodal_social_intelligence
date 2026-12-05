import subprocess,json,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parent;C=R.parent/'colab_v1';CLI=Path.cwd()/'final_study_20261120/.colab-bin/colab';S='srer-six-hour-a100-probe'
(R/'stage.lock').mkdir()
def call(args):
 q=subprocess.run([str(CLI),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
 if q.returncode:raise RuntimeError('Colab operation failed; raw output suppressed to protect runtime URLs')
 return q.stdout.decode()
def upload(local,remote):call(['upload','-s',S,str(local),remote])
try:
 m=json.loads((C/'upload_manifest.json').read_text())
 with (C/'payload.tar.gz').open('rb') as f:
  for i,part in enumerate(m['parts']):
   b=f.read(16*1024*1024);assert hashlib.sha256(b).hexdigest()==part['sha256'];p=R/part['name'];p.write_bytes(b)
   upload(p,'/content/srer-matched-v1/'+part['name']);p.unlink()
   (R/'stage_progress.json').write_text(json.dumps({'uploaded_parts':i+1,'total':len(m['parts'])}))
 upload(C/'upload_manifest.json','/content/upload_manifest.json');upload(C/'assemble.py','/content/assemble.py')
 call(['ssh','-s',S,'--','python','/content/assemble.py'])
 for name,src in [('train_matched_colab_v1.py',R/'train_matched_colab_v1.py'),('input_scan_reference.json',C/'input_scan_reference.json'),('accept_supervisor_v2.py',C/'accept_supervisor_v2.py')]:upload(src,'/content/'+name)
 (R/'STAGING_COMPLETE.json').write_text(json.dumps({'upload_verified':True,'scientific_training':False}))
except BaseException as e:
 (R/'STAGING_FAILED.json').write_text(json.dumps({'error':repr(e)}));raise
