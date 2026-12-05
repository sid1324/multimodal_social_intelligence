"""Analyze complete oracle controls only; never promote this to learned-selector evidence."""
import json,hashlib
from pathlib import Path
import numpy as np
from admission import admit
P=Path(__file__).resolve().parent;protocol=json.loads((P/'protocol.json').read_text());ids=protocol['ids']
admitted=admit(P)
gold={r['id']:r for r in map(json.loads,(P.parent/'data/transfer_videonorms542_gold.jsonl').read_text().splitlines())}
conds=protocol['conditions'];all_scores={};means={}
for arm in protocol['arms']:
 d=P/'results'/arm;s=json.loads((d/'summary.json').read_text())
 assert s['status']=='complete' and s['n']==96
 assert (d/'COMPLETE').read_text().strip()==hashlib.sha256((d/'summary.json').read_bytes()).hexdigest()
 scores={c:[] for c in conds};acc={c:[] for c in conds}
 for i in ids:
  for c in conds:
   r=json.loads((d/(hashlib.sha256((i+'|'+c).encode()).hexdigest()+'.json')).read_text())
   assert r['id']==i and r['condition']==c and r['group_id']==gold[i]['group_id']
   lp=np.array(r['log_probs']);assert lp.shape==(2,) and np.isfinite(lp).all() and abs(np.logaddexp(*lp))<1e-6
   scores[c].append(float(-lp[gold[i]['label']]));acc[c].append(int(lp.argmax()==gold[i]['label']))
 all_scores[arm]={c:np.array(v) for c,v in scores.items()}
 means[arm]={c:{'nll':float(np.mean(scores[c])),'accuracy':float(np.mean(acc[c]))} for c in conds}
assert len({gold[i]['group_id'] for i in ids})==32
rng=np.random.default_rng(20261126);ix=rng.integers(0,32,(40000,32));contrasts={}
for arm in protocol['arms']:
 for ctrl in ['uniform8','random_window']:
  delta=all_scores[arm]['oracle_event']-all_scores[arm][ctrl];boot=delta[ix].mean(axis=1)
  contrasts[arm+'_oracle_minus_'+ctrl]={'nll_difference':float(delta.mean()),'interval_99_1667':np.quantile(boot,[.05/12,1-.05/12]).tolist()}
out={'scope':'Exploratory privileged-timestamp oracle; not learned method efficacy or independent confirmation','n_groups':32,'means':means,'contrasts':contrasts,'limits':['Six corrected exploratory contrasts.','No effect establishes where to look spatially.','Annotation-guided and random-window-width branches both use privileged temporal information.','All542parent results were exposed before this protocol; do not claim fresh validation.']}
(P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
