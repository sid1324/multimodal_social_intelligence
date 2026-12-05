import json,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parent.parent;F=R/'permutation_v1';P=F/'payload';P.mkdir(parents=True,exist_ok=True);old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ids=json.loads((R/'prompt_tests_v2/freeze.json').read_text())['ids'];rows={d['id']:d for d in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())};(P/'inputs.jsonl').write_text(''.join(json.dumps(rows[i])+'\n' for i in ids))
for i in ids:
 s=old/'media'/rows[i]['sheet_path'];d=P/'media'/rows[i]['sheet_path'];d.parent.mkdir(parents=True,exist_ok=True)
 if not d.exists():os.link(s,d)
f={'ids':ids,'arms':['B1','H-R'],'conditions':['clean','rotate1','rotate2','rotate3'],'scope':'32 fixed previously selected Screen-A cases; diagnostic only','permutation':'four cyclic permutations of first4 action/justification pairs together; None position5 fixed; remap predictions to original options','selection':'no outcome selection; same32 as prior prompt diagnostic','no_recipe_tuning':True};(F/'freeze.json').write_text(json.dumps(f,indent=2)+'\n')
prot=json.loads((R/'payload/protocol.json').read_text());prot.update(stage='permutation_v1',ids=ids,arms=f['arms'],conditions=f['conditions'],freeze_sha256=sha(F/'freeze.json'));(P/'protocol.json').write_text(json.dumps(prot,indent=2)+'\n')
refs={}
for arm in f['arms']:
 c=json.loads((R/'payload'/f'{arm}.json').read_text());c['output']='/data/srer_permutation_v1/outputs/'+arm;(P/f'{arm}.json').write_text(json.dumps(c,indent=2)+'\n')
 for p in (R/'full_stage/download/outputs'/arm).glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('condition')=='clean' and d.get('id') in ids:refs[arm+'|'+d['id']]=d
assert len(refs)==64;(P/'bridge_references.json').write_text(json.dumps(refs)+'\n')
s=(R/'screen_b_full_v1/payload/worker.py').read_text().replace("for row in rows:\n for condition in ('clean',):","for original in rows:\n for rotation,condition in enumerate(('clean','rotate1','rotate2','rotate3')):\n  row=original.copy();order=list(range(rotation,4))+list(range(rotation))+[4]\n  row['behaviors']=[original['behaviors'][k] for k in order]\n  row['justifications']=[original['justifications'][k] for k in order]")
s=s.replace("if reference is not None:","record['option_order']=order\n  if reference is not None and condition=='clean':").replace("count,len(rows),'elapsed'","count,len(rows)*4,'elapsed'")
(P/'worker.py').write_text(s)
m={}
for folder in ['accepted_port','adapters']:
 for p in (old/folder).rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'):m[str(p.relative_to(old))]=sha(p)
for p in P.rglob('*'):
 if p.is_file() and p.name!='manifest.json':m[str(p.relative_to(P))]=sha(p)
(P/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
s=(R/'full_stage/run.py').read_text().replace('srer-rapid-screen-full-v1','srer-permutation-v1').replace('rapid_screen_full_v1','srer_permutation_v1').replace('timeout=4350','timeout=1100').replace('timeout=4250','timeout=1000').replace('timeout=4900','timeout=1400').replace('max_containers=3','max_containers=2').replace("['B1','H-T','H-R']","['B1','H-R']")
s=s.replace(" (ROOT/'launch.lock').mkdir()"," budget=json.loads((ROOT/'budget_admission.json').read_text())\n if not budget['admitted'] or budget['overall_reserved_after']>110 or budget['modal_reserved_after']>50:raise RuntimeError('Budget denied')\n (ROOT/'launch.lock').mkdir()")
(F/'run.py').write_text(s);(F/'budget_admission.json').write_text(json.dumps({'admitted':True,'overall_reserved_after':110,'modal_reserved_after':50,'reserved_this_run':1.7,'gpu_workers':2,'hard_seconds_each':1100,'retries':0},indent=2))
