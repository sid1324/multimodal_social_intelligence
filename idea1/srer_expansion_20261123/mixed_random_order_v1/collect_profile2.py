"""Read-only bounded collector plus scoped stop; never launches GPU work."""
from pathlib import Path
import subprocess,json,time,hashlib
P=Path(__file__).resolve().parent; CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal']; APP='ap-408dal9vX5h64aMf7I3UAK'; VOL='srer-attention32-20261126'
(P/'profile2_collector.lock').mkdir()
def call(args):return subprocess.run(CLI+args,capture_output=True,text=True,timeout=120)
start=time.monotonic();receipt=None
while time.monotonic()-start<2200:
 got=call(['volume','get',VOL,'/mixed_random_order_v1/profile2_exit.json','-'])
 if got.returncode==0:
  receipt=json.loads(got.stdout);break
 time.sleep(30)
if receipt is not None:
 (P/'audit/profile2_remote_exit.json').write_text(json.dumps(receipt,indent=2))
 dest=P/'profile2_download';dest.mkdir(exist_ok=False)
 got=call(['volume','get',VOL,'/mixed_random_order_v1/',str(dest)])
 (P/'profile2_download.log').write_text(got.stdout+got.stderr)
 if got.returncode==0:
  hashes={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
  (P/'audit/profile2_download_COMPLETE.json').write_text(json.dumps({'download_exit':0,'sha256':hashes,'scientific_training':False},indent=2))
# Timeout exists remotely even if this process disappears. Stop only this study app.
got=call(['app','stop',APP,'--yes']);(P/'audit/profile2_stop.txt').write_text(got.stdout+got.stderr)
got=call(['app','list','--json'])
if got.returncode==0:
 state=next((x for x in json.loads(got.stdout) if x['app_id']==APP),None)
 (P/'audit/profile2_terminal_state.json').write_text(json.dumps(state,indent=2))
print(json.dumps({'receipt':receipt,'collected':receipt is not None}),flush=True)
