"""Fixed exposed-test replication analysis; no fitting or model selection."""
import hashlib,json,math
from pathlib import Path
from paired_statistics import compare
S=Path(__file__).resolve().parents[1];O=S/'replication_normlens_v1';R=S/'runs/normlens_ncsa_replication_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protocol=json.loads((O/'protocol.json').read_text())
assert sha(O/'gold.json')==protocol['gold_sha256'] and sha(O/'inputs.json')==protocol['inputs_sha256']
goldrows=json.loads((O/'gold.json').read_text());gold={x['example_id']:x for x in goldrows};inputs={x['id']:x for x in json.loads((O/'inputs.json').read_text())}
assert len(gold)==len(goldrows)==291 and set(gold)==set(inputs)
cohort=[{'id':i,'group_id':g['group_id']} for i,g in gold.items()];assert len({x['group_id'] for x in cohort})==253
out={'scope':'Exposed historical NormLens test replication of fixed selected seed17 exports; separate matched A100 evaluation','protocol_sha256':sha(O/'protocol.json'),'hardware_amendment_sha256':sha(O/'hardware_amendment.json'),'n':291,'groups':253,'arms':{},'contrasts':{}};scores={};identities=[]
for arm in ['B1','H-T','H-R']:
 p=R/arm;cfg=json.loads((O/(arm+'_ncsa_test.json')).read_text());progress=json.loads((p/'progress.json').read_text());identity=json.loads((p/'identity.json').read_text());identities.append(identity)
 assert progress['status']=='complete' and progress['completed']==291 and progress['predictions_sha256']==sha(p/'predictions.jsonl')
 for key in ['arm','inputs_sha256','acceptance_sha256','export_sha256','validation_module_sha256']:assert identity[key]==cfg[key],key
 assert identity['script_sha256']==sha(S/'scripts/evaluate_normlens_replication.py') and identity['seed']==17
 rows=[json.loads(l) for l in (p/'predictions.jsonl').read_text().splitlines()];assert len(rows)==291 and {x['example_id'] for x in rows}==set(gold)
 scores[arm]=[];details=[]
 for x in rows:
  i=x['example_id'];assert x==json.loads((p/(i+'.json')).read_text()) and x['identity_sha256']==sha(p/'identity.json') and x['serializer']==inputs[i]['reference']
  lp=x['full_logprobs'];assert len(lp)==3 and all(math.isfinite(v) for v in lp)
  m=max(lp);z=m+math.log(sum(math.exp(v-m) for v in lp));lp=[v-z for v in lp];q=gold[i]['vote_probs'];assert abs(sum(q)-1)<1e-10
  loss=-sum(a*b for a,b in zip(q,lp));scores[arm].append({'id':i,'score':loss});details.append({'id':i,'loss':loss,'prediction':max(range(3),key=lambda k:lp[k]),'label':gold[i]['unique_mode']})
 classes={}
 for k,label in enumerate(['Wrong','Okay','Impossible']):
  rr=[x for x in details if x['label']==k];classes[label]={'n':len(rr),'conditional_vote_nll':sum(x['loss'] for x in rr)/len(rr),'recall':sum(x['prediction']==k for x in rr)/len(rr)}
 out['arms'][arm]={'predictions_sha256':sha(p/'predictions.jsonl'),'identity_sha256':sha(p/'identity.json'),'conditional_vote_nll':sum(x['score'] for x in scores[arm])/291,'class_descriptives':classes}
assert len({x['acceptance_sha256'] for x in identities})==1 and len({x['script_sha256'] for x in identities})==1
for base in ['B1','H-R']:
 result=compare(cohort,scores['H-T'],scores[base],reps=protocol['bootstrap_replicates'],seed=protocol['bootstrap_seed'])
 result['adjusted_ci97_5']=result.pop('ci97_5_bonferroni_two_endpoints');result['family']='Two predeclared contrasts, Bonferroni 97.5% two-sided percentile intervals';result['supports_directional_replication']=result['adjusted_ci97_5'][1]<0;out['contrasts']['H-T minus '+base]=result
out['both_contrasts_support_directional_replication']=all(x['supports_directional_replication'] for x in out['contrasts'].values())
out['limits']=['One training seed; intervals measure test-source sampling conditional on fixed checkpoints','Previously exposed test, not independent confirmation of subsequent changes','A100 inference and AWS training; do not pool scores with AWS evaluation','Class analyses descriptive, not additional confirmatory endpoints']
p=O/'results.json'
if p.exists() and json.loads(p.read_text())!=out:raise ValueError('Existing analysis differs; preserve prior version')
p.write_text(json.dumps(out,indent=2)+'\n');(R/'COMPLETE').write_text(json.dumps({a:out['arms'][a]['predictions_sha256'] for a in out['arms']},sort_keys=True)+'\n');print(json.dumps(out,indent=2))
