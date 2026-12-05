"""Post-screen descriptive analysis; no recipe selection or inference."""
import json,sys,runpy,contextlib,io
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R))
from scoring import recipe
sys.argv=['analyze_screen.py','--cache',str(R/'full_stage/download/outputs')]
with contextlib.redirect_stdout(io.StringIO()):x=runpy.run_path(str(R/'analyze_screen.py'))
cache,gold,plan=x['cache'],x['gold'],x['plan']
out={'scope':'post-screen descriptive visual-dependence audit; not confirmation or recipe selection','splits':{}}
for split,ids in plan['cohorts'].items():
 d={}
 for arm in ['B1','H-T','H-R']:
  d[arm]={}
  for joint in [False,True]:
   clean=[recipe([cache[i,arm,'clean']],joint=joint) for i in ids]
   rows={}
   for condition in ['clean','mismatch','blank','text']:
    pred=[recipe([cache[i,arm,condition]],joint=joint) for i in ids]
    rows[condition]={'joint_accuracy':sum(p==(gold[i]['correct_idx'],)*2 for p,i in zip(pred,ids))/len(ids),'prediction_agreement_with_clean':sum(p==q for p,q in zip(pred,clean))/len(ids)}
   d[arm]['joint' if joint else 'sequential']=rows
 out['splits'][split]={'n':len(ids),'arms':d}
out['descriptive_interactions']={}
for split,ids in plan['cohorts'].items():
 rows=np.array([[float(recipe([cache[i,a,c]])==(gold[i]['correct_idx'],)*2) for a,c in [('B1','clean'),('B1','mismatch'),('H-R','clean'),('H-R','mismatch')]] for i in ids])
 groups=sorted({gold[i]['group_id'] for i in ids});sums=np.array([rows[[gold[i]['group_id']==g for i in ids]].sum(0) for g in groups]);sizes=np.array([sum(gold[i]['group_id']==g for i in ids) for g in groups]);rng=np.random.default_rng(20261127);ix=rng.integers(0,len(groups),(20000,len(groups)));C=np.array([-1,1,1,-1]);bs=(sums[ix].sum(1)/sizes[ix].sum(1)[:,None])@C
 out['descriptive_interactions'][split]={'HR_clean_minus_mismatch_minus_B1_clean_minus_mismatch':float(rows.mean(0)@C),'ci95_descriptive':np.quantile(bs,[.025,.975]).tolist(),'source_groups':len(groups)}
(F/'visual_controls_results.json').write_text(json.dumps(out,indent=2)+'\n')
for split,d in out['splits'].items():
 print(split,d['n'])
 for arm,a in d['arms'].items():print(arm,{c:round(v['joint_accuracy']*100,2) for c,v in a['sequential'].items()})
