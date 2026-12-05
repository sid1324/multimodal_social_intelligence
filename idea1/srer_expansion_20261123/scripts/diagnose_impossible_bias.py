"""Development-only descriptive mechanism diagnostics; no new model inference."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
R=Path(__file__).resolve().parents[2]/'multimodal_social_intelligence/grounded_norm_sft';S=Path(__file__).resolve().parents[1];P=R/'provenance';inventory={}
def read(p):
 raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();side=Path(str(p)+'.sha256')
 if side.exists():assert side.read_text().split()[0]==h,str(p)
 inventory[str(p)]={'sha256':h,'sidecar_verified':side.exists()};return json.loads(raw)
gold={r['example_id']:r for r in map(json.loads,(R/'private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()) if r['split']=='dev'}
def stats(vals):
 ids=sorted(vals);groups=defaultdict(list)
 for i in ids:groups[gold[i]['group_id']].append(vals[i])
 arr=np.array([[sum(v),len(v)] for k,v in sorted(groups.items())]);rng=np.random.default_rng(20261124);idx=rng.integers(len(arr),size=(10000,len(arr)));sums=arr[idx].sum(axis=1);draws=sums[:,0]/sums[:,1]
 return {'n':len(ids),'groups':len(arr),'mean':float(np.mean(list(vals.values()))),'ci95_descriptive':np.quantile(draws,[.025,.975]).tolist(),'positive':sum(v>0 for v in vals.values()),'negative':sum(v<0 for v in vals.values())}
def strata(vals):return {name:stats({i:v for i,v in vals.items() if pred(gold[i])}) for name,pred in [('all',lambda g:True),('wrong_okay',lambda g:g['unique_mode'] in [0,1]),('impossible',lambda g:g['unique_mode']==2)]}
d=read(P/'psc_revised_potency_49715255/diagnostic.json');assert d['dose']==.5
out={'scope':'Exploratory development diagnostics. Intervals unadjusted, no confirmatory family, not causal proof. Frozen-base probe128 selected supported examples; not full dev.','frozen_base':{},'trained_probes':{},'clean_dev':{},'calibration_crossfit':{}}
for f in ['D','FA']:
 for c in ['target','random']:
  vals={r['example_id']:float(softmax(r['grid'][f+'_'+c]['answer_logits'])[2]-softmax(r['grid']['clean']['answer_logits'])[2]) for r in d['rows']};assert set(vals)<=set(gold);out['frozen_base'][f+'_'+c]=strata(vals)
 vals={r['example_id']:float(softmax(r['grid'][f+'_target']['answer_logits'])[2]-softmax(r['grid'][f+'_random']['answer_logits'])[2]) for r in d['rows']};out['frozen_base'][f+'_target_minus_random']=strata(vals)
models={}
for arm,folder in [('H-T','psc_hybrid_ht_49736076'),('H-R','psc_hybrid_hr_49736084')]:
 for p in sorted((P/folder).rglob('c2-raw.json')):
  d=read(p);update=int(p.parent.name[1:]);out['trained_probes'][arm+'/'+str(update)]={}
  for f in ['D','FA']:
   vals={r['example_id']:float(softmax(r['probes'][f]['answer']['answer_logits'])[2]-softmax(r['clean']['answer_logits'])[2]) for r in d['rows']};out['trained_probes'][arm+'/'+str(update)][f]=strata(vals)
 for epoch,update in enumerate([87,174,261],1):
  directory=next((P/folder).rglob('u'+str(update).zfill(5)));rr=[read(p) for p in sorted(directory.glob('clean-*.json')) if p.name!='clean-cohort.json'];mm={r['example_id']:r['answer']['answer_logits'] for r in rr};assert len(rr)==len(mm)==len(gold) and set(mm)==set(gold);models[arm+'/'+str(epoch)]=mm
for ep in range(3):
 p=next((P/'psc_b1_complete_49659163').rglob(f'dev_epoch{ep}/predictions.jsonl'));rr=[json.loads(x) for x in p.read_text().splitlines()];assert {r['example_id'] for r in rr}==set(gold);models['B1/'+str(ep+1)]={r['example_id']:r['full_logprobs'] for r in rr}
ids=sorted(gold);q=np.array([gold[i]['vote_probs'] for i in ids]);modes=np.array([gold[i]['unique_mode'] if gold[i]['unique_mode'] is not None else -1 for i in ids]);fold=np.array([int(hashlib.sha256(gold[i]['group_id'].encode()).hexdigest(),16)%5 for i in ids])
def summary(logits):
 lp=log_softmax(logits,axis=1);pr=np.exp(lp);pred=lp.argmax(1);res={'nll':float(-(q*lp).sum(1).mean()),'mean_p_impossible':float(pr[:,2].mean())}
 for k,name in [(0,'wrong'),(1,'okay'),(2,'impossible')]:
  take=modes==k;res[name]={'n':int(take.sum()),'recall':float((pred[take]==k).mean()),'mean_p_impossible':float(pr[take,2].mean())}
 return res
for key,mm in models.items():out['clean_dev'][key]=summary(np.array([mm[i] for i in ids]))
# Fixed 3-parameter calibrator; five group-hashed folds; all arms and all epochs reported.
# Descriptive only: dev previously selected checkpoints; no test outputs used here.
for key,mm in models.items():
 logits=np.array([mm[i] for i in ids]);cal=np.zeros_like(logits);fits=[]
 for k in range(5):
  train=fold!=k;test=~train
  def transform(x,l):return l/np.exp(x[0])+np.array([x[1],x[2],0])
  def fun(x):return float(-(q[train]*log_softmax(transform(x,logits[train]),axis=1)).sum(1).mean())
  opt=minimize(fun,[0.,0.,0.],method='L-BFGS-B',bounds=[(-2,2),(-3,3),(-3,3)]);assert opt.success,opt.message
  cal[test]=transform(opt.x,logits[test]);fits.append({'fold':k,'parameters':opt.x.tolist(),'train_n':int(train.sum()),'test_n':int(test.sum())})
 out['calibration_crossfit'][key]={'summary':summary(cal),'fits':fits}
out['calibration_protocol']='Exploratory fixed temperature+2class-bias calibration; five SHA256(group_id)mod5 folds; no hyperparameter search; all arms/epochs. Data previously used for training checkpoint selection, not independent confirmation.'
(S/'audit/reassessment/impossible_bias_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n');(S/'audit/reassessment/impossible_bias_inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
for k,x in out['frozen_base'].items():print(k,'wrong_okay',x['wrong_okay'])
for k,x in out['clean_dev'].items():print(k,'nll',round(x['nll'],6),'Pimp',round(x['mean_p_impossible'],5),'WrongRecall',x['wrong']['recall'],'calNLL',round(out['calibration_crossfit'][k]['summary']['nll'],6))
