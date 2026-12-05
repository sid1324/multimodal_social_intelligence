"""Read-only bounded collector plus scoped stop; never launches GPU work."""
from pathlib import Path
import subprocess,json,time,hashlib
P=Path(__file__).resolve().parent; CLI=['/Users/siddharthsingh/.local/bin/uvx','--from','modal','modal']; APP='ap-byz97HMsKMJUfpbZxRXIM2'; VOL='srer-attention32-20261126'
(P/'profile4_collector.lock').mkdir()
def call(args):return subprocess.run(CLI+args,capture_output=True,text=True,timeout=120)
start=time.monotonic();receipt=None
while time.monotonic()-start<2200:
 got=call(['volume','get',VOL,'/mixed_random_order_v1/profile4_exit.json','-'])
 if got.returncode==0:
  receipt=json.JSONDecoder().raw_decode(got.stdout)[0];break
 time.sleep(30)
if receipt is not None:
 (P/'audit/profile4_remote_exit.json').write_text(json.dumps(receipt,indent=2))
 dest=P/'profile4_download';dest.mkdir(exist_ok=False)
 hashes={}
 for rel in ['profile4_exit.json','profile4.log','profile4/receipt.json','profile4/timings.json','profile4/scan_progress.json','profile4/input_scan.json']:
  target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True)
  got=call(['volume','get',VOL,'/mixed_random_order_v1/'+rel,str(target)])
  if got.returncode==0 and target.is_file():hashes[rel]=hashlib.sha256(target.read_bytes()).hexdigest()
 (P/'audit/profile4_download_COMPLETE.json').write_text(json.dumps({'terminal_receipt_saved':True,'downloaded_sha256':hashes,'scientific_training':False},indent=2))
# Timeout exists remotely even if this process disappears. Stop only this study app.
got=call(['app','stop',APP,'--yes']);(P/'audit/profile4_stop.txt').write_text(got.stdout+got.stderr)
got=call(['app','list','--json'])
if got.returncode==0:
 state=next((x for x in json.loads(got.stdout) if x['app_id']==APP),None)
 (P/'audit/profile4_terminal_state.json').write_text(json.dumps(state,indent=2))
print(json.dumps({'receipt':receipt,'collected':receipt is not None}),flush=True)
