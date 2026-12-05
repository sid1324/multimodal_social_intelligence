"""Full fixed Screen-B factorial comparison. Admit all records before reading gold."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R))
from scoring import recipe,matrix
ap=argparse.ArgumentParser();ap.add_argument('--cache',type=Path,required=True);args=ap.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
freeze=json.loads((F/'freeze.json').read_text());cache={};old={}
old_hashes=json.loads((F/'prior_cache_hashes.json').read_text())
for path,digest in old_hashes.items():
 p=Path(path)
 if sha(p)!=digest:raise ValueError('Prior cache changed')
 d=json.loads(p.read_text());old[d['id'],d['arm']]=d
expected={(i,a) for i in freeze['new454_ids']+freeze['bridge_ids'] for a in freeze['arms']}
new_protocol_sha=sha(F/'payload/protocol.json')
for p in args.cache.rglob('*.json'):
 d=json.loads(p.read_text())
 if 'scores' not in d:continue
 key=d['id'],d['arm']
 if key not in expected or key in cache:raise ValueError('Unexpected or duplicated record')
 if d['condition']!='clean' or d['protocol_sha256']!=new_protocol_sha:raise ValueError('Condition/protocol drift')
 matrix(d);cache[key]=d
if set(cache)!=expected:raise ValueError(f'Incomplete full-B cache {len(cache)}/{len(expected)}')
for i in freeze['bridge_ids']:
 for a in freeze['arms']:
  x,y=cache[i,a],old[i,a]
  if x['hardware']!=y['hardware'] or x['export_sha256']!=y['export_sha256']:raise ValueError('Bridge identity differs')
  for c,p in zip(x['scores'],y['scores']):
   if c['prompt_sha256']!=p['prompt_sha256'] or c['candidate_tokens']!=p['candidate_tokens']:raise ValueError('Bridge serialization differs')
   if max(abs(v-w) for v,w in zip(c['sum_logprobs'],p['sum_logprobs']))>.001:raise ValueError('Bridge numerical drift')
  del cache[i,a]
cache.update(old)
if len(cache)!=1036:raise ValueError('Expected518x2 records')
if len({json.dumps(d['hardware'],sort_keys=True) for d in cache.values()})!=1:raise ValueError('Mixed runtime hardware')
for a in freeze['arms']:
 if len({d['export_sha256'] for d in cache.values() if d['arm']==a})!=1:raise ValueError('Mixed checkpoints')
# No model outcomes selected the cohort. Gold is opened only after complete admission.
gold={r['id']:r for r in map(json.loads,(R.parent/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())}
for i in freeze['full_ids']:
 for a in freeze['arms']:
  if cache[i,a]['group_id']!=gold[i]['group_id']:raise ValueError('Source group mismatch')
methods=[('B1_seq','B1',False),('B1_joint','B1',True),('HR_seq','H-R',False),('HR_joint','H-R',True)]
per={};correct=[];groups=[]
for i in freeze['full_ids']:
 g=gold[i]['correct_idx'];entry={};groups.append(gold[i]['group_id']);accuracy=[]
 for name,a,joint in methods:
  pred=recipe([cache[i,a]],joint=joint);accuracy.append(int(pred==(g,g)))
  entry[name]={'action':pred[0],'justification':pred[1],'joint_correct':pred==(g,g),'action_correct':pred[0]==g,'justification_correct':pred[1]==g,'same_index':pred[0]==pred[1]}
 for a in freeze['arms']:
  m=matrix(cache[i,a]);pred=max(range(5),key=lambda k:m[k][k]);entry[a+'_diagonal_diagnostic']={'choice':pred,'correct':pred==g}
 correct.append(accuracy);per[i]=entry
correct=np.array(correct,dtype=float)
contrasts={'checkpoint_under_sequential':[-1,0,1,0],'joint_within_B1':[-1,1,0,0],'joint_within_HR':[0,0,-1,1],'combined_vs_baseline':[-1,0,0,1],'interaction':[1,-1,-1,1]}
C=np.array(list(contrasts.values()),dtype=float).T
keys=sorted(set(groups));gi={g:i for i,g in enumerate(keys)};sums=np.zeros((len(keys),4));sizes=np.zeros(len(keys))
for g,row in zip(groups,correct):sums[gi[g]]+=row;sizes[gi[g]]+=1
rng=np.random.default_rng(20261127);draws=[]
for start in range(0,20000,200):
 indices=rng.integers(0,len(keys),size=(min(200,20000-start),len(keys)))
 means=sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)[:,None];draws.append(means@C)
draws=np.concatenate(draws);points=correct.mean(axis=0)@C
comparison={name:{'difference':float(points[k]),'ci95_descriptive':np.quantile(draws[:,k],[.025,.975]).tolist(),'ci99_five_contrast_family':np.quantile(draws[:,k],[.005,.995]).tolist()} for k,name in enumerate(contrasts)}
strata={}
for label,ids in [('full518',freeze['full_ids']),('new454',freeze['new454_ids']),('previous64',freeze['prior64_ids'])]:
 strata[label]={name:{metric:sum(per[i][name][metric] for i in ids)/len(ids) for metric in ['joint_correct','action_correct','justification_correct','same_index']} for name,_,_ in methods}
mechanism={}
for a,prefix in [('B1','B1'),('H-R','HR')]:
 seq,joint=prefix+'_seq',prefix+'_joint';ids=freeze['full_ids']
 mechanism[a]={'joint_rescues':sum(not per[i][seq]['joint_correct'] and per[i][joint]['joint_correct'] for i in ids),'joint_regressions':sum(per[i][seq]['joint_correct'] and not per[i][joint]['joint_correct'] for i in ids),'changed_action_count':sum(per[i][seq]['action']!=per[i][joint]['action'] for i in ids),'changed_pair_count':sum((per[i][seq]['action'],per[i][seq]['justification'])!=(per[i][joint]['action'],per[i][joint]['justification']) for i in ids),'diagonal_only_accuracy':sum(per[i][a+'_diagonal_diagnostic']['correct'] for i in ids)/len(ids)}
gain=comparison['combined_vs_baseline']['difference'];decision='GO_TO_RECIPE_FREEZE_ONLY' if gain>=.06 else 'NO_GO' if gain<=.03 else 'INCONCLUSIVE'
out={'scope':freeze['scope'],'n':518,'source_groups':len(keys),'means':strata,'contrasts':comparison,'mechanism':mechanism,'gate':decision,'independent_confirmation_available':False,'limitations':freeze['limitations'],'freeze_sha256':sha(F/'freeze.json'),'bootstrap_reps':20000}
save(F/'results.json',out);save(F/'predictions.json',per);print(json.dumps(out,indent=2))
