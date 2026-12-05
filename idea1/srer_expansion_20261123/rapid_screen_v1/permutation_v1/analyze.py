import json,sys,hashlib,argparse
from pathlib import Path
from collections import Counter
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R));from scoring import recipe,matrix
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);a=p.parse_args();f=json.loads((F/'freeze.json').read_text());expected={(i,arm,c) for i in f['ids'] for arm in f['arms'] for c in f['conditions']};cache={}
for p in a.cache.rglob('*.json'):
 d=json.loads(p.read_text())
 if 'scores' not in d:continue
 k=d['id'],d['arm'],d['condition'];assert k in expected and k not in cache;assert d['protocol_sha256']==hashlib.sha256((F/'payload/protocol.json').read_bytes()).hexdigest();matrix(d);cache[k]=d
assert set(cache)==expected
assert len({json.dumps(d['hardware'],sort_keys=True) for d in cache.values()})==1
for arm in f['arms']:
 assert len({d['export_sha256'] for d in cache.values() if d['arm']==arm})==1
 for i in f['ids']:assert cache[i,arm,'clean'].get('bridge_max_abs_error',1)<=.001
for (i,arm,c),d in cache.items():
 r=f['conditions'].index(c);assert d['option_order']==list(range(r,4))+list(range(r))+[4]
gold={d['id']:d for d in map(json.loads,(R.parent/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())};out={'scope':'post-screen32-case option-order diagnostic; all4 paired rotations, None fixed; no confirmation','n':len(f['ids']),'arms':{}}
for arm in f['arms']:
 results={}
 for joint in [False,True]:
  label='joint' if joint else 'sequential';bycond={};pred={}
  for c in f['conditions']:
   position=[];correct=[]
   for i in f['ids']:
    d=cache[i,arm,c];a,j=recipe([d],joint=joint);order=d['option_order'];mapped=(order[a],order[j]);pred[i,c]=mapped;position.append(a+1);correct.append(mapped==(gold[i]['correct_idx'],)*2)
   bycond[c]={'accuracy':sum(correct)/len(correct),'chosen_displayed_action_positions':dict(Counter(position))}
  results[label]={'conditions':bycond,'mean_over_all_rotations':sum(v['accuracy'] for v in bycond.values())/4,'all_four_predictions_agree':sum(len({pred[i,c] for c in f['conditions']})==1 for i in f['ids']),'rotated_decision_agreement_with_original':sum(pred[i,c]==pred[i,'clean'] for i in f['ids'] for c in f['conditions'][1:])/(len(f['ids'])*3)}
 out['arms'][arm]=results
(F/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
