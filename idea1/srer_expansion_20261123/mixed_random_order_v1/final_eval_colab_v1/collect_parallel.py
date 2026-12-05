from pathlib import Path
import subprocess,time,tarfile,hashlib,json,io,datetime
p=Path(__file__).resolve().parent;work=Path.cwd();(p/'parallel_collector.lock').mkdir();out=p/'parallel_backups';out.mkdir(exist_ok=True)
ssh=['ssh','-i',str(work/'srer-aws.pem'),'-o','UserKnownHostsFile=/tmp/srer-aws-known-hosts','-o','BatchMode=yes','-o','ConnectTimeout=15','ubuntu@54.227.37.31'];done=False;deadline=time.time()+10*3600
while time.time()<deadline:
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 try:
  if not done:
   q=subprocess.run(ssh+['cat /home/ubuntu/srer-study/final_eval_v1/snapshot.tar.gz'],capture_output=True,timeout=60)
   if q.returncode==0 and q.stdout:
    with tarfile.open(fileobj=io.BytesIO(q.stdout),mode='r:gz') as t:
     manifest=json.load(t.extractfile('snapshot_manifest.json'))
     for name,h in manifest.items():assert hashlib.sha256(t.extractfile(name).read()).hexdigest()==h
     terminal=any(x in manifest for x in ['SHARD_COMPLETE.json','SHARD_FAILED.json'])
    target=out/(stamp+'.tar.gz');target.write_bytes(q.stdout);target.with_suffix('.COMPLETE.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(q.stdout).hexdigest(),'files':len(manifest),'artifact_verified':True,'scientific_complete':'SHARD_COMPLETE.json' in manifest}));print(stamp,'AWS snapshot verified',len(manifest),flush=True)
    if terminal:
     subprocess.run(ssh+["printf '%s' '{\"local_archive_verified\":true}' > /home/ubuntu/srer-study/final_eval_v1/BACKUP_ACK.json"],timeout=30);done=True
 except Exception as e:print(stamp,repr(e),flush=True)
 if done:break
 time.sleep(90)
