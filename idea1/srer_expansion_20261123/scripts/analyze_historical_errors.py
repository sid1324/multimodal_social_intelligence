"""Descriptive reanalysis of frozen historical outputs. No training or test tuning."""
import json,math,hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];S=ROOT/'srer_expansion_20261123';R=ROOT/'multimodal_social_intelligence/grounded_norm_sft'
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x]
gold={x['example_id']:x for x in rows(R/'private/prepare_normlens_v1/normlens_examples.jsonl') if x['split']=='test'}
models={};provenance={}
for arm,fn in [('B1','psc_b1_conditions_test_v1.json'),('H-T','psc_ht_corrected_primary_scored_v1.json'),('H-R','psc_hr_corrected_primary_scored_v1.json')]:
 d=json.loads((R/'provenance'/fn).read_text())['inputs']['image']['predictions'];p=Path(d['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==d['sha256'];rr=rows(p);assert len(rr)==len(gold) and {x['example_id'] for x in rr}==set(gold)
 models[arm]={};provenance[arm]=d
 for x in rr:
  i=x['example_id'];lp=x['full_logprobs'];m=max(lp);z=m+math.log(sum(math.exp(v-m) for v in lp));lp=[v-z for v in lp];q=gold[i]['vote_probs'];pred=max(range(3),key=lambda k:lp[k]);models[arm][i]={'nll':-sum(a*b for a,b in zip(q,lp)),'pred':pred,'p':[math.exp(v) for v in lp]}
accepted=json.loads((ROOT/'multimodal_social_intelligence/idea1/midterm_vrs/results/accepted_seed17.json').read_text())
for a in models:assert abs(sum(x['nll'] for x in models[a].values())/len(gold)-accepted['conditions'][a]['image']['seed_mean']['cond_nll'])<1e-12
out={'scope':'Post-hoc descriptive analysis on exposed historical test; no new confirmatory tests','provenance':provenance,'strata':{},'influence':{},'examples':{}}
for axis in ['unique_mode','agreement_stratum']:
 out['strata'][axis]={}
 for category in sorted({str(x[axis]) for x in gold.values()}):
  ids=[i for i,g in gold.items() if str(g[axis])==category];o={'n':len(ids),'n_groups':len({gold[i]['group_id'] for i in ids}),'arms':{}}
  for a in models:
   hard=[i for i in ids if gold[i]['unique_mode'] is not None]
   o['arms'][a]={'nll':sum(models[a][i]['nll'] for i in ids)/len(ids),'accuracy':sum(models[a][i]['pred']==gold[i]['unique_mode'] for i in hard)/len(hard) if hard else None,'pred_impossible_rate':sum(models[a][i]['pred']==2 for i in ids)/len(ids),'mean_p_impossible':sum(models[a][i]['p'][2] for i in ids)/len(ids)}
  o['HT_minus_B1_contribution_total_nll']=sum(models['H-T'][i]['nll']-models['B1'][i]['nll'] for i in ids)/len(gold)
  out['strata'][axis][category]=o
for b in ['B1','H-R']:
 diff={i:models['H-T'][i]['nll']-models[b][i]['nll'] for i in gold};groups=defaultdict(list)
 for i,v in diff.items():groups[gold[i]['group_id']].append(v)
 total=sum(diff.values());loo=[(total-sum(v))/(len(gold)-len(v)) for v in groups.values()]
 out['influence'][b]={'total_delta':total/len(gold),'leave_one_group_out_range':[min(loo),max(loo)],'items_improved':sum(v<0 for v in diff.values()),'items_worsened':sum(v>0 for v in diff.values()),'largest_group_absolute_contribution':max(abs(sum(v))/len(gold) for v in groups.values())}
 ordered=sorted(diff,key=diff.get)
 out['examples'][b]={}
 for name,ids in [('largest_improvements',ordered[:8]),('largest_regressions',ordered[-8:])]:
  out['examples'][b][name]=[{'id':i,'action':gold[i]['action'],'image':gold[i]['image'],'vote_probs':gold[i]['vote_probs'],'mode':gold[i]['unique_mode'],'agreement':gold[i]['agreement_stratum'],'delta_nll':diff[i],'HT':models['H-T'][i],b:models[b][i]} for i in ids]
(S/'audit/reassessment/historical_error_analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['provenance','examples']},indent=2))
