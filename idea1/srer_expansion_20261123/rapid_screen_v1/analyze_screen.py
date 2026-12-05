"""Admit the complete fixed cache before opening local gold. Exploratory only."""
import argparse,json,hashlib
from pathlib import Path
from scoring import recipe,matrix
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);args=p.parse_args()
R=Path(__file__).resolve().parent;plan=json.loads((R/'screen_plan.json').read_text())
ids=plan['cohorts']['A']+plan['cohorts']['B'];expected={(i,a,c) for i in ids for a in ['B1','H-T','H-R'] for c in ['clean','mismatch','blank','text']};cache={}
for path in args.cache.rglob('*.json'):
 row=json.loads(path.read_text())
 if 'scores' not in row:continue
 key=(row['id'],row['arm'],row['condition'])
 if key not in expected:raise ValueError('Unexpected cell '+str(key))
 if key in cache:raise ValueError('Duplicate cell '+str(key))
 matrix(row);cache[key]=row
if set(cache)!=expected:raise ValueError(f'Incomplete cache: {len(cache)}/{len(expected)}; no efficacy analysis')
if len({json.dumps(r['hardware'],sort_keys=True) for r in cache.values()})!=1:raise ValueError('Hardware differs')
if len({r['protocol_sha256'] for r in cache.values()})!=1:raise ValueError('Protocol differs')
for arm in ['B1','H-T','H-R']:
 if len({r['export_sha256'] for r in cache.values() if r['arm']==arm})!=1:raise ValueError('Checkpoint identity changed')
gold={r['id']:r for r in map(json.loads,(R.parent/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())}
recipes=[]
for arm in ['B1','H-T','H-R']:
 for joint in (False,True):recipes.append((arm+('_joint' if joint else '_sequential'),[arm],None,0,joint))
for condition,weights in [('mismatch',[.25,.5,1.]),('blank',[.25,.5,1.]),('text',[.5,1.])]:
 for w in weights:
  for joint in (False,True):recipes.append((f'B1_{condition}_{w}_{joint}',['B1'],condition,w,joint))
for joint in (False,True):recipes.append((f'ensemble_{joint}',['B1','H-T','H-R'],None,0,joint))
results={}
for name,arms,condition,weight,joint in recipes:
 predictions={}
 for i in ids:
  pred=recipe([cache[i,a,'clean'] for a in arms],[cache[i,a,condition] for a in arms] if condition else None,weight,joint)
  g=gold[i]['correct_idx'];predictions[i]={'action':pred[0],'justification':pred[1],'joint_correct':pred==(g,g),'action_correct':pred[0]==g,'justification_correct':pred[1]==g}
 results[name]={'per_item':predictions,'A_joint_accuracy':sum(predictions[i]['joint_correct'] for i in plan['cohorts']['A'])/len(plan['cohorts']['A'])}
# Select on A only; then report B for that frozen choice and baseline. No B-based modifications.
winner=sorted(results,key=lambda n:(-results[n]['A_joint_accuracy'],len(next(x[1] for x in recipes if x[0]==n)),n))[0]
out={'scope':'exposed exploratory screening; not confirmation','selection':winner,'A':{n:r['A_joint_accuracy'] for n,r in results.items()},'B':{n:sum(results[n]['per_item'][i]['joint_correct'] for i in plan['cohorts']['B'])/len(plan['cohorts']['B']) for n in set([winner,'B1_sequential'])},'plan_sha256':hashlib.sha256((R/'screen_plan.json').read_bytes()).hexdigest()}
(R/'screen_results.json').write_text(json.dumps(out,indent=2)+'\n');(R/'screen_all_predictions.json').write_text(json.dumps(results)+'\n');print(json.dumps(out,indent=2))
