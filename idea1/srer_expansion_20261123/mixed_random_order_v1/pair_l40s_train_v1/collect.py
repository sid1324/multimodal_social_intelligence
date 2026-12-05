"""Bounded read-only result collection for this single job; never submits/retries work."""
from pathlib import Path
import subprocess,json,time,hashlib
P=Path(__file__).resolve().parent;V='srer-attention32-20261126';R='matched_l40s_training_v1';A='ap-LzM8qdIBnit7WsTENC1nWF'
(P/'collector.lock').mkdir();start=time.monotonic()
def call(args):return subprocess.run(['modal',*args],capture_output=True,text=True,timeout=120)
def read(name):
 q=call(['volume','get',V,'/'+R+'/'+name,'-'])
 if q.returncode:return None
 return json.JSONDecoder().raw_decode(q.stdout)[0]
terminal=None;seen={}
while time.monotonic()-start<24000:
 for arm in ['baseline','random']:
  if arm in seen:continue
  for name in ['FAILED.json','COMPLETE.json']:
   x=read(arm+'/'+name)
   if x is not None:
    seen[arm]={'terminal':name,'receipt':x};(P/('remote_'+arm+'_'+name)).write_text(json.dumps(x,indent=2));break
 if len(seen)==2:terminal=seen;break
 time.sleep(60)
if terminal:
 dest=P/'download';dest.mkdir(exist_ok=True);queue=[R];hashes={};errors=[]
 while queue:
  root=queue.pop();q=call(['volume','ls',V,'/'+root,'--json'])
  if q.returncode:errors.append(root);continue
  for e in json.loads(q.stdout):
   rel=e['filename']
   if e['type']=='dir':queue.append(rel);continue
   # Disposable acceptance tensors remain preserved in Modal; keep scarce Mac disk for trained checkpoints.
   if rel.endswith(('.pt','.safetensors')):continue
   out=dest/Path(rel).relative_to(R);out.parent.mkdir(parents=True,exist_ok=True)
   q=call(['volume','get',V,'/'+rel,str(out)])
   if q.returncode:errors.append(rel);continue
   h=hashlib.sha256()
   with out.open('rb') as f:
    for b in iter(lambda:f.read(8388608),b''):h.update(b)
   hashes[str(out.relative_to(dest))]=h.hexdigest()
 (P/'download_manifest.json').write_text(json.dumps({'terminal':terminal,'sha256':hashes,'errors':errors,'all_checkpoint_and_adapter_tensors_preserved_on_volume_not_downloaded':True},indent=2))
 if not errors:(P/'DOWNLOAD_COMPLETE.json').write_text(json.dumps({'files':len(hashes),'terminal':terminal}))
 # The function ends itself; no unrelated app is stopped.
print(json.dumps({'terminal':terminal,'elapsed':time.monotonic()-start}))
