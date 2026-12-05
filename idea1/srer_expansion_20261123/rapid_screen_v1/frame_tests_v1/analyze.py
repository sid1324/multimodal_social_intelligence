import argparse,json,sys,hashlib
from pathlib import Path
F=Path(__file__).resolve().parent;sys.path.insert(0,str(F.parent))
from scoring import recipe,matrix
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);args=p.parse_args()
freeze=json.loads((F/'gpu_freeze.json').read_text());ids=freeze['ids'];expected={(i,c) for i in ids for c in freeze['conditions']};cache={}
protocol_hash=hashlib.sha256((F/'payload/protocol.json').read_bytes()).hexdigest()
for path in args.cache.rglob('*.json'):
 r=json.loads(path.read_text())
 if 'scores' not in r:continue
 k=r['id'],r['condition']
 if k not in expected or k in cache or r['arm']!='B1' or r['protocol_sha256']!=protocol_hash:raise ValueError('Record identity mismatch')
 matrix(r);cache[k]=r
if set(cache)!=expected:raise ValueError(f'Incomplete cache {len(cache)}/{len(expected)}; no efficacy analysis')
if len({json.dumps(r['hardware'],sort_keys=True) for r in cache.values()})!=1 or len({r['export_sha256'] for r in cache.values()})!=1:raise ValueError('Mixed hardware/checkpoints')
for i in ids:
 if cache[i,'uniform8'].get('clean_repeat_max_error',1)>.001:raise ValueError('Clean repeat not admitted')
gold={r['id']:r for r in map(json.loads,(F.parent.parent/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())}
results={};predictions={}
for i in ids:
 matrix(cache[i,'uniform8'])
for condition in freeze['conditions']+['four_offsets']:
 for joint in [False,True]:
  name=condition+('_joint' if joint else '_sequential');preds={i:recipe([cache[i,'offset'+str(k)] for k in range(4)] if condition=='four_offsets' else [cache[i,condition]],joint=joint) for i in ids}
  predictions[name]={i:{'action':a,'justification':j,'correct':(a,j)==(gold[i]['correct_idx'],gold[i]['correct_idx'])} for i,(a,j) in preds.items()}
  results[name]={'joint_accuracy':sum(p==(gold[i]['correct_idx'],gold[i]['correct_idx']) for i,p in preds.items())/len(ids),'correct_count':sum(p==(gold[i]['correct_idx'],gold[i]['correct_idx']) for i,p in preds.items()),'action_accuracy':sum(p[0]==gold[i]['correct_idx'] for i,p in preds.items())/len(ids)}
for condition in ['offset0','offset1','offset2','offset3','uniform16','uniform32','four_offsets']:
 for joint in [False,True]:
  suffix='_joint' if joint else '_sequential';name=condition+suffix;baseline='uniform8'+suffix
  results[name]['delta_vs_clean_same_selection']=results[name]['joint_accuracy']-results[baseline]['joint_accuracy']
  results[name]['rescues']=sum(predictions[name][i]['correct'] and not predictions[baseline][i]['correct'] for i in ids)
  results[name]['regressions']=sum(not predictions[name][i]['correct'] and predictions[baseline][i]['correct'] for i in ids)
out={'scope':'16-case exposed Screen-A exploratory frame diagnostic; fixed pixel budget changes temporal coverage and per-frame resolution','n':len(ids),'results':results,'freeze_sha256':hashlib.sha256((F/'gpu_freeze.json').read_bytes()).hexdigest()}
(F/'results.json').write_text(json.dumps(out,indent=2)+'\n');(F/'predictions.json').write_text(json.dumps(predictions)+'\n');print(json.dumps(out,indent=2))
