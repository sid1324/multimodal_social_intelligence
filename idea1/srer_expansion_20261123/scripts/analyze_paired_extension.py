"""Admit all fixed cells, then report every registered exploratory contrast."""
import json,math,random,hashlib
from pathlib import Path
from collections import defaultdict
from transfer_score import score
from transfer_statistics import percentile
from paired_eval_role import cells,verified_cell
S=Path(__file__).resolve().parents[1];O=S/'paired_parallel_v2';E=O/'evaluation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(v,m):
 if not v:raise ValueError(m)
def main():
 protocol=read(E/'protocol.json');plan=read(O/'plan.json');roles=protocol['roles']
 require(set(roles)=={r['name'] for r in plan['roles']},'Role set changed')
 manifest=read(E/'implementation.json')
 for p,h in manifest['files'].items():require(sha(S.parent/p)==h,'Evaluator/protocol changed')
 predictions={d:{r:[] for r in roles} for d in ['NormLens','VideoNorms','EgoNormia']};receipts=[];prompts={};common=None;exports={}
 for role in roles:
  definition=next(r for r in plan['roles'] if r['name']==role)
  proof=read(O/'exports_verified'/(role+'.json'))
  require(proof['status']=='deep_export_verified' and proof['plan_sha256']==sha(O/'plan.json'),'Invalid export admission')
  for p,h in proof['files'].items():require(sha(p)==h,'Export changed after verification')
  adapter=O/'runs'/role/'exports'/definition['arm'];exports[role]=sha(adapter/'export_report.json')
  own_export=read(adapter/'export_report.json')
  for name,d,inp,n in cells():
   root=E/'runs'/role/name;require(verified_cell(root,n),'Incomplete fixed cell '+role+'/'+name)
   identity=read(root/'identity.json');ih=sha(root/'identity.json')
   require(identity['arm']==definition['arm'] and identity['seed']==17,'Arm or seed mismatch')
   require(identity['export_sha256']==exports[role],'Wrong model export')
   require(identity['inputs_sha256']==sha(inp)==protocol['inputs'][str(inp.relative_to(S.parent))],'Input binding mismatch')
   require(identity['acceptance_sha256']==sha(Path(plan['native_summary'])),'Hardware acceptance mismatch')
   script='evaluate_paired_normlens.py' if d=='normlens' else 'evaluate_paired_transfer.py'
   require(identity.get('script_sha256',identity.get('code_sha256'))==sha(S/'scripts'/script),'Evaluator mismatch')
   rows=[json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
   inputs=read(inp) if d=='normlens' else [json.loads(x) for x in inp.read_text().splitlines()]
   key='example_id' if d=='normlens' else 'id';ids=[r['id'] for r in inputs]
   require(len(rows)==n and [r[key] for r in rows]==ids and len(set(ids))==n,'Exact ordered cohort mismatch')
   dataset={'normlens':'NormLens','videonorms':'VideoNorms','egonormia':'EgoNormia'}[d]
   for r in rows:
    require(r['identity_sha256']==ih,'Per-item identity changed')
    file=root/((r[key]+'.json') if d=='normlens' else hashlib.sha256(r[key].encode()).hexdigest()+'.json')
    require(read(file)==r,'Per-item differs from aggregate')
    prompt=r['serializer']['prompt_sha256'] if d=='normlens' else r['prompt_sha256'];pk=(dataset,r[key])
    if pk in prompts:require(prompts[pk]==prompt,'Across-role prompt mismatch')
    else:prompts[pk]=prompt
   if d=='normlens':
    ti=identity['training_identity'];p=ti['protocol']
    shared=tuple(p[k] for k in ['port_source_sha256','port_pins_sha256','input_contract_sha256','native_acceptance_sha256'])+(ti['adapter_init'],)
    if common is None:common=shared
    else:require(shared==common,'Unmatched training/source/runtime')
    require(ti['arm']==definition['arm'],'Wrong training lineage')
   else:
    require(identity['checkpoint_sha256']==own_export['identity']['checkpoint_sha256'],'Wrong selected checkpoint')
    require(identity['validator_sha256']==sha(S/'scripts/replication_validation.py'),'Validator mismatch')
   predictions[dataset][role].extend(rows);receipts.append({'role':role,'cell':name,'n':n,'identity_sha256':ih,'predictions_sha256':sha(root/'predictions.jsonl')})
 require(len(receipts)==44,'All44 cells required before efficacy inspection')
 # Gold is opened only after every fixed cell is admitted.
 for p,h in protocol['gold_files'].items():require(sha(S.parent/p)==h,'Frozen gold changed')
 nl=read(S/'replication_normlens_v1/gold.json');vn=[json.loads(x) for x in (S/'data/transfer_videonorms542_gold.jsonl').read_text().splitlines()]
 egoids={r['id'] for r in read(S/'ego_source_disjoint_v1/cohort.json')};ego=[json.loads(x) for x in (S/'data/transfer_ego1853_gold.jsonl').read_text().splitlines() if json.loads(x)['id'] in egoids]
 require(len(nl)==291 and len(vn)==542 and len(ego)==1026,'Gold cohort changed')
 scores={d:{} for d in predictions}
 for role in roles:
  g={r['example_id']:r for r in nl};rr=[]
  for r in predictions['NormLens'][role]:
   lp=r['full_logprobs'];require(len(lp)==3 and all(math.isfinite(v) for v in lp),'Nonfinite NL')
   m=max(lp);z=m+math.log(sum(math.exp(v-m) for v in lp));q=g[r['example_id']]['vote_probs'];require(abs(sum(q)-1)<1e-10,'Invalid gold distribution')
   rr.append({'id':r['example_id'],'group_id':g[r['example_id']]['group_id'],'score':-sum(a*(b-z) for a,b in zip(q,lp))})
  scores['NormLens'][role]=rr;scores['VideoNorms'][role]=score('videonorms',vn,predictions['VideoNorms'][role]);scores['EgoNormia'][role]=score('egonormia',ego,predictions['EgoNormia'][role])
 results={'status':'all44fixed_cells_admitted','scope':'Exploratory one-seed A100 retraining; all evaluation cohorts previously exposed','protocol_sha256':sha(E/'protocol.json'),'training_plan_sha256':sha(O/'plan.json'),'analysis_sha256':sha(__file__),'datasets':{},'limitations':protocol['policy']}
 alpha=(1-protocol['per_contrast_confidence'])/2
 for dataset,arms in scores.items():
  result={'n':len(arms[roles[0]]),'means':{r:sum(x['score'] for x in rows)/len(rows) for r,rows in arms.items()},'contrasts':{}}
  if dataset=='EgoNormia':result['parse_valid_counts']={r:sum(x['parse_valid'] for x in rows) for r,rows in arms.items()}
  for target,base in protocol['contrasts']:
   a={r['id']:r for r in arms[target]};b={r['id']:r for r in arms[base]};require(set(a)==set(b),'Unpaired scoring')
   grouped=defaultdict(list)
   for i in sorted(a):
    require(a[i]['group_id']==b[i]['group_id'],'Source mismatch');grouped[a[i]['group_id']].append(a[i]['score']-b[i]['score'])
   totals=[(sum(grouped[g]),len(grouped[g])) for g in sorted(grouped)];rng=random.Random(protocol['bootstrap']['seed']);draws=[]
   for _ in range(protocol['bootstrap']['samples']):
    sample=rng.choices(totals,k=len(totals));draws.append(sum(v for v,n in sample)/sum(n for v,n in sample))
   draws.sort();ci=[percentile(draws,alpha),percentile(draws,1-alpha)];diff=sum(v for v,n in totals)/sum(n for v,n in totals)
   result['contrasts'][target+' minus '+base]={'difference':diff,'family_adjusted_ci':ci,'confidence':protocol['per_contrast_confidence'],'n_groups':len(totals),'direction':'higher' if dataset=='EgoNormia' else 'lower','favorable_interval_excludes_zero':ci[0]>0 if dataset=='EgoNormia' else ci[1]<0}
  results['datasets'][dataset]=result
 out=E/'analysis';require(not out.exists(),'Preserve prior analysis');out.mkdir()
 (out/'admission.json').write_text(json.dumps({'cells':receipts,'exports':exports},indent=2)+'\n')
 for d,arms in scores.items():
  for r,rows in arms.items():(out/(d+'_'+r+'_scores.jsonl')).write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows))
 (out/'results.json').write_text(json.dumps(results,indent=2)+'\n');(out/'COMPLETE').write_text(sha(out/'results.json')+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
