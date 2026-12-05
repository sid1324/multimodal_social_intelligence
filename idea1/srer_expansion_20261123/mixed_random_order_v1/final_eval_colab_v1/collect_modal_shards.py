from pathlib import Path
import subprocess,time,json,hashlib
p=Path(__file__).resolve().parent;dest=p/'modal_shard_backups';dest.mkdir(exist_ok=True);deadline=time.time()+6*3600;done=set()
while time.time()<deadline and len(done)<2:
 for i in [1,2]:
  if i in done:continue
  root='/final_matched_shard'+str(i)+'_v1';d=dest/str(i);d.mkdir(exist_ok=True)
  terminal=None
  for name in ['COMPLETE.json','FAILED.json']:
   q=subprocess.run(['modal','volume','get','srer-attention32-20261126',root+'/'+name,str(d/name)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60)
   if q.returncode==0:terminal=name;break
  if terminal:
   
   for arm in ['baseline','random']:
    subprocess.run(['modal','volume','get','srer-attention32-20261126',root+'/evaluation/results_'+arm+'_shard'+str(i)+'/',str(d)+'/'],check=True,timeout=240)
   manifest={str(f.relative_to(d)):hashlib.sha256(f.read_bytes()).hexdigest() for f in d.rglob('*') if f.is_file()}
   (dest/(str(i)+'.COMPLETE.json')).write_text(json.dumps({'artifact_hashes':manifest,'terminal_receipt':terminal,'scientific_complete':terminal=='COMPLETE.json'}));done.add(i);print('Backed up shard',i,terminal,flush=True)
 if len(done)<2:time.sleep(300)
