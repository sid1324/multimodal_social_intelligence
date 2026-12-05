"""Analyze only complete fixed three-arm observer results; no partial efficacy reads."""
import json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;protocol=json.loads((P/'protocol.json').read_text());ids=protocol['ids']
fields=['normalized_entropy','visual_mass','effective_patches','top_quarter_mass'];arms={}
for arm in ['B1','H-T','H-R']:
 d=P/'runs'/arm;s=json.loads((d/'summary.json').read_text())
 assert (d/'COMPLETE').read_text().strip()==hashlib.sha256((d/'summary.json').read_bytes()).hexdigest()
 assert s['status']=='complete' and s['n']==len(ids)==32
 rows=[]
 for i in ids:
  r=json.loads((d/(hashlib.sha256(i.encode()).hexdigest()+'.json')).read_text());assert r['id']==i and r['native_logits_exact'] and len(r['layers'])==8
  heads=[h for layer in r['layers'].values() for h in layer];assert len(heads)==128
  rows.append([sum(h[k] for h in heads)/128 for k in fields])
 arms[arm]=np.array(rows)
rng=np.random.default_rng(20261126);indices=rng.integers(0,32,(40000,32));result={'status':'complete descriptive exposed-cohort analysis; attention is not causal grounding','n':32,'fields':fields,'means':{a:dict(zip(fields,v.mean(0).tolist())) for a,v in arms.items()},'contrasts':{}}
for a,b in [('H-T','B1'),('H-R','B1'),('H-T','H-R')]:
 diff=arms[a]-arms[b];boot=diff[indices].mean(1)
 result['contrasts'][a+' minus '+b]={k:{'mean':float(diff[:,j].mean()),'interval_98_3333':np.quantile(boot[:,j],[.05/6,1-.05/6]).tolist(),'primary':k=='normalized_entropy'} for j,k in enumerate(fields)}
result['multiplicity']='Three primary entropy contrasts; secondary intervals descriptive, not correction across all12 comparisons'
(P/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
