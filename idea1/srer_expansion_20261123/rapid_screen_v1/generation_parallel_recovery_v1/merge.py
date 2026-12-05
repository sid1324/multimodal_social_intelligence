import json,hashlib,sys,subprocess
from pathlib import Path
F=Path(__file__).resolve().parent;freeze=json.loads((F/'freeze.json').read_text());records=json.loads((F/'cached_records.json').read_text());root=F/'download/outputs'
if not root.exists():root=F/'download'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for shard in freeze['shards']:
 folder=root/shard['shard'];assert (folder/'COMPLETE').read_text().strip()==sha(folder/'summary.json')
 got={}
 for p in folder.glob('*.json'):
  d=json.loads(p.read_text())
  if 'best' not in d:continue
  assert d['id'] not in got and d['protocol_sha256']==freeze['original_protocol_sha256'];got[d['id']]=d
 assert set(got)==set(shard['ids'])
 for i,d in got.items():
  if i==freeze['bridge_id']:
   old=records[i];assert d['hardware']==old['hardware'] and d['export_sha256']==old['export_sha256']
   assert d['best']['token_ids']==old['best']['token_ids']
   assert (d['justification'] is None)==(old['justification'] is None)
   if d['justification']:assert d['justification']['token_ids']==old['justification']['token_ids']
  else:assert i not in records;records[i]=d
assert set(records)==set(freeze['full_ids'])
merged=F/'admitted_cache';merged.mkdir(exist_ok=True)
for i,d in records.items():(merged/(hashlib.sha256(i.encode()).hexdigest()+'.json')).write_text(json.dumps(d))
p=subprocess.run([sys.executable,str(F/'analyze.py'),'--cache',str(merged)],capture_output=True,text=True)
(F/'analysis.log').write_text(p.stdout+p.stderr);(F/'analysis_exit.json').write_text(json.dumps({'exit_code':p.returncode}));raise SystemExit(p.returncode)
