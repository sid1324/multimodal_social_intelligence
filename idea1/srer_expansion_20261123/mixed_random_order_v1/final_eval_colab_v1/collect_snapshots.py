from pathlib import Path
import subprocess,time,json,tarfile,hashlib,datetime
D=Path(__file__).resolve().parent;O=D/'snapshots';O.mkdir(exist_ok=True);cli=str(D.parents[2].parent/'final_study_20261120/.colab-bin/colab')
# Workspace-relative CLI resolved explicitly below.
cli=str(Path('final_study_20261120/.colab-bin/colab').resolve());session='srer-final-eval-l4-v1';deadline=time.monotonic()+4500;seen=set()
while time.monotonic()<deadline:
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');p=O/(stamp+'.tar.gz')
 try:
  subprocess.run([cli,'download','-s',session,'/content/srer-matched-v1/native_snapshot.tar.gz',str(p)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True,timeout=90)
  with tarfile.open(p) as tar:
   m=json.load(tar.extractfile('SNAPSHOT_MANIFEST.json'))
   for name,digest in m['sha256'].items():assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest
  signature=json.dumps(m['sha256'],sort_keys=True)
  if signature in seen:p.unlink()
  else:
   seen.add(signature);(O/(stamp+'.COMPLETE.json')).write_text(json.dumps({'archive':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'files':len(m['sha256']),'artifact_snapshot_only':True},indent=2));print(stamp,'verified snapshot',len(m['sha256']),flush=True)
  if 'native_queue1/CONTROLLER_FINISHED.json' in m['sha256']:
   subprocess.run([cli,'stop','-s',session],check=True,timeout=90);(D/'COLLECTOR_FINISHED.json').write_text(json.dumps({'snapshot':stamp,'study_runtime_stop_requested':True}));break
 except Exception as e:print(stamp,type(e).__name__,flush=True)
 time.sleep(60)
