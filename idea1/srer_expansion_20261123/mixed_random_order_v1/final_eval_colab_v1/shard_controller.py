import os,json,time,subprocess,threading,tarfile,hashlib,sys
from pathlib import Path
r=Path(os.environ['SRER_RUN_ROOT']);shard=int(sys.argv[1]);limit=int(sys.argv[2]);(r/'shard_owner.lock').mkdir();end=time.monotonic()+limit;stop=threading.Event()
def snapshot():
 paths=list((r/'evaluation').glob('results_*_shard*/*.json'))+list(r.glob('*receipt.json'))+list(r.glob('SHARD_*.json'))
 manifest={str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths};(r/'snapshot_manifest.json').write_text(json.dumps(manifest))
 with tarfile.open(r/'snapshot.tmp','w:gz') as t:
  for f in paths+[r/'snapshot_manifest.json']:t.add(f,arcname=str(f.relative_to(r)))
 (r/'snapshot.tmp').replace(r/'snapshot.tar.gz')
def backups():
 while not stop.wait(120):snapshot()
threading.Thread(target=backups,daemon=True).start()
try:
 for arm in ['baseline','random']:
  with (r/(arm+'_shard.log')).open('w') as log:
   q=subprocess.run([sys.executable,str(r/'evaluation/shard_worker.py'),'--arm',arm,'--shard',str(shard)],stdout=log,stderr=subprocess.STDOUT,timeout=max(1,end-time.monotonic()-60))
  (r/(arm+'_exit_receipt.json')).write_text(json.dumps({'code':q.returncode,'utc_unix':time.time()}))
  if q.returncode:raise RuntimeError(arm+' failed')
 (r/'SHARD_COMPLETE.json').write_text(json.dumps({'shard':shard,'time':time.time()}))
except BaseException as e:
 (r/'SHARD_FAILED.json').write_text(json.dumps({'error':repr(e),'time':time.time()}))
finally:
 stop.set();snapshot()
 if os.environ.get('AWS_STOP_AFTER_BACKUP')=='1':
  deadline=time.monotonic()+600
  while time.monotonic()<deadline and not (r/'BACKUP_ACK.json').exists():time.sleep(10)
  subprocess.run(['sudo','shutdown','-h','now'])
