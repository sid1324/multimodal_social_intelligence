"""Prepare the missing full-B H-T comparison without launching compute."""
import json,hashlib,os,shutil
from pathlib import Path
R=Path(__file__).resolve().parent.parent;F=R/'targeted_full_b_v1';P=F/'payload';P.mkdir(parents=True,exist_ok=True)
base=R/'screen_b_full_v1/payload';old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for src in (base/'media').rglob('*'):
 if src.is_file():
  dst=P/'media'/src.relative_to(base/'media');dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.exists():os.link(src,dst)
for name in ['inputs.jsonl','worker.py']:
 shutil.copyfile(base/name,P/name)
f=json.loads((R/'screen_b_full_v1/freeze.json').read_text());f.update(arms=['H-T'],scope='post-screen targeted checkpoint comparison; previously exposed full-B, not confirmation')
(F/'freeze.json').write_text(json.dumps(f,indent=2)+'\n')
protocol=json.loads((base/'protocol.json').read_text());protocol.update(stage='targeted_full_b_v1',arms=['H-T'],freeze_sha256=sha(F/'freeze.json'))
(P/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
c=json.loads((R/'payload/H-T.json').read_text());c['output']='/data/srer_targeted_full_b_v1/outputs/H-T';(P/'H-T.json').write_text(json.dumps(c,indent=2)+'\n')
refs={}
for p in (R/'full_stage/download/outputs/H-T').glob('*.json'):
 d=json.loads(p.read_text())
 if d.get('condition')=='clean' and d.get('id') in f['prior64_ids']:refs[d['id']]=d
assert len(refs)==64
# Preserve the original bridge file structure.
reference_files=[p.name for p in base.glob('*reference*')];print('Reference templates',reference_files)
for name in reference_files:
 original=json.loads((base/name).read_text());print(name,type(original).__name__,list(original)[:3])
(F/'cached64.json').write_text(json.dumps(refs)+'\n')
(F/'PREPARED_PENDING.json').write_text(json.dumps({'launched':False,'requires':['budget approval','bridge reference integration','manifest regeneration','collector and analysis validation'],'new_scored_items':len(f['new454_ids']),'estimated_gpu_minutes':49,'suggested_hard_limit_seconds':3600,'suggested_reservation_usd':2.8},indent=2)+'\n')
