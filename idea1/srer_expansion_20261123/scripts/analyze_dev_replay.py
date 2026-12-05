"""Descriptive fixed development-tier replay and calibration control."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize
from paired_statistics import compare
S=Path(__file__).resolve().parents[1];W=S.parent;O=S/'development_replay_v1';R=S/'runs/normlens_ncsa_dev_replay_v1';T=S/'runs/normlens_ncsa_replication_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
gold={r['example_id']:r for r in map(json.loads,(W/'multimodal_social_intelligence/grounded_norm_sft/private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()) if r['split']=='dev'}
ids=sorted(gold);assert len(ids)==296;q=np.array([gold[i]['vote_probs'] for i in ids]);cohort=[{'id':i,'group_id':gold[i]['group_id']} for i in ids];fold=np.array([int(hashlib.sha256(gold[i]['group_id'].encode()).hexdigest(),16)%5 for i in ids])
tgold={r['example_id']:r for r in json.loads((S/'replication_normlens_v1/gold.json').read_text())};ti=sorted(tgold);tq=np.array([tgold[i]['vote_probs'] for i in ti]);tc=[{'id':i,'group_id':tgold[i]['group_id']} for i in ti]
def losses(l,q):return -(q*log_softmax(l,axis=1)).sum(1)
def paired(c,a,b):return compare(c,[{'id':x['id'],'score':float(v)} for x,v in zip(c,a)],[{'id':x['id'],'score':float(v)} for x,v in zip(c,b)],20000,20261125)
def transform(x,l):return l/np.exp(x[0])+np.array([x[1],x[2],0.])
def fit(l,q):
 opt=minimize(lambda x:float(losses(transform(x,l),q).mean()),[0.,0.,0.],method='L-BFGS-B',bounds=[(-2,2),(-3,3),(-3,3)])
 if not opt.success:raise ValueError(opt.message)
 return opt.x
out={'scope':'Descriptive development replay and exploratory calibration; not confirmatory efficacy or equivalence','protocol_sha256':sha(O/'protocol.json'),'arms':{},'contrasts':{}};raw={};aws={};caltest={};caldev={}
for arm in ['B1','H-T','H-R']:
 p=R/arm;cfg=json.loads((O/(arm+'_ncsa_preflight.json')).read_text());pr=json.loads((p/'progress.json').read_text());identity=json.loads((p/'identity.json').read_text());assert pr['status']=='complete' and pr['completed']==296 and pr['predictions_sha256']==sha(p/'predictions.jsonl')
 for key in ['arm','inputs_sha256','acceptance_sha256','export_sha256','validation_module_sha256']:assert identity[key]==cfg[key]
 assert identity['script_sha256']==sha(S/'scripts/evaluate_normlens_dev_replay.py')
 rows=[json.loads(x) for x in (p/'predictions.jsonl').read_text().splitlines()];rr={r['example_id']:r for r in rows};refs={r['id']:r for r in json.loads((O/(arm+'_preflight_inputs.json')).read_text())};assert len(rows)==len(rr)==296 and set(rr)==set(refs)==set(ids)
 for i,r in rr.items():
  assert r==json.loads((p/(i+'.json')).read_text()) and r['identity_sha256']==sha(p/'identity.json') and r['serializer']==refs[i]['reference'];assert r['development_drift']['same_run_max_abs']<=r['development_drift']['sealed_tolerance']
 l=np.array([rr[i]['full_logprobs'] for i in ids]);a=np.array([refs[i]['reference_full_logprobs'] for i in ids]);assert np.isfinite(l).all() and np.isfinite(a).all();raw[arm]=losses(l,q);aws[arm]=losses(a,q)
 cf=np.zeros_like(l);fits=[]
 for k in range(5):
  tr=fold!=k;te=~tr;params=fit(l[tr],q[tr]);cf[te]=transform(params,l[te]);fits.append(params.tolist())
 caldev[arm]=losses(cf,q);params=fit(l,q)
 assert sha(T/arm/'predictions.jsonl')==json.loads((S/'replication_normlens_v1/results.json').read_text())['arms'][arm]['predictions_sha256']
 tr={r['example_id']:r for r in map(json.loads,(T/arm/'predictions.jsonl').read_text().splitlines())};assert set(tr)==set(ti);tl=np.array([tr[i]['full_logprobs'] for i in ti]);caltest[arm]=losses(transform(params,tl),tq)
 gapchange=(l[:,1:]-l[:,:1])-(a[:,1:]-a[:,:1]);steps=np.rint(np.abs(gapchange)/.125).astype(int)
 out['arms'][arm]={'predictions_sha256':sha(p/'predictions.jsonl'),'aws_dev_nll':float(aws[arm].mean()),'a100_dev_nll':float(raw[arm].mean()),'a100_minus_aws':paired(cohort,raw[arm],aws[arm]),'argmax_flips':int((l.argmax(1)!=a.argmax(1)).sum()),'max_absolute_logprob_difference':float(np.abs(l-a).max()),'gap_grid_diagnostic':{'n_gaps':int(steps.size),'zero_steps':int((steps==0).sum()),'one_step':int((steps==1).sum()),'two_or_more_steps':int((steps>=2).sum()),'max_distance_from_0_125_grid':float(np.max(np.abs(np.abs(gapchange)/.125-steps)))},'crossfit_dev_nll':float(caldev[arm].mean()),'crossfit_parameters':fits,'full_dev_calibration_parameters':params.tolist(),'raw_test_nll':float(losses(tl,tq).mean()),'calibrated_test_nll_exploratory':float(caltest[arm].mean())}
for b in ['B1','H-R']:
 out['contrasts']['H-T minus '+b]={'AWS_dev':paired(cohort,aws['H-T'],aws[b]),'A100_dev':paired(cohort,raw['H-T'],raw[b]),'A100_minus_AWS_contrast_change':paired(cohort,raw['H-T']-raw[b],aws['H-T']-aws[b]),'crossfit_calibrated_dev':paired(cohort,caldev['H-T'],caldev[b]),'calibrated_test_exploratory':paired(tc,caltest['H-T'],caltest[b])}
out['limitations']=['Intervals descriptive95%; no equivalence or multiplicity-adjusted success claim','Development previously used for checkpoint selection','Calibration fit on development only, but test already exposed','Changes conflate recorded training-evaluation path and hardware; not hardware-only causal attribution','One seed; no training-variance claim','Calibration intervals condition on fitted parameters; bootstrap does not refit calibrators']
(O/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');(R/'COMPLETE').write_text(json.dumps({a:out['arms'][a]['predictions_sha256'] for a in out['arms']},sort_keys=True)+'\n')
print(json.dumps({'arms':{a:{k:v for k,v in d.items() if k in ['aws_dev_nll','a100_dev_nll','argmax_flips','crossfit_dev_nll','raw_test_nll','calibrated_test_nll_exploratory']} for a,d in out['arms'].items()},'contrast_changes':{a:d['A100_minus_AWS_contrast_change'] for a,d in out['contrasts'].items()}},indent=2))
