"""Frozen complete-cohort analysis. Input is a JSON list of matched per-item records.
Each row: seed, item_id, group_id, baseline_correct, random_correct.
No rows may be omitted for invalid outputs; those must have correct=0.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def analyze(rows, expected_ids, expected_seeds, draws=20000):
 if len(expected_ids)!=918 or len(set(expected_ids))!=918:raise ValueError('Expected exact918 distinct items')
 if expected_seeds not in ([17],[17,29],[17,29,43]):raise ValueError('Unregistered seed list')
 by={};groups={}
 for r in rows:
  key=(r['seed'],r['item_id'])
  if key in by:raise ValueError('Duplicate row')
  if any(r[k] not in (0,1) for k in ('baseline_correct','random_correct')):raise ValueError('Nonbinary correctness')
  if r['item_id'] in groups and groups[r['item_id']]!=r['group_id']:raise ValueError('Group mapping differs across seeds')
  groups[r['item_id']]=r['group_id'];by[key]=r
 expected={(s,i) for s in expected_seeds for i in expected_ids}
 if set(by)!=expected:raise ValueError('Incomplete or altered cohort; no primary efficacy analysis')
 group_names=sorted(set(groups.values()));index={g:j for j,g in enumerate(group_names)}
 sums=np.zeros((len(expected_seeds),len(group_names)));counts=np.zeros(len(group_names))
 for i in expected_ids:counts[index[groups[i]]]+=1
 for si,s in enumerate(expected_seeds):
  for i in expected_ids:
   r=by[s,i];sums[si,index[groups[i]]]+=r['random_correct']-r['baseline_correct']
 rng=np.random.Generator(np.random.PCG64(20261127));boot=[];conditional=[]
 for _ in range(draws):
  gi=rng.integers(0,len(group_names),len(group_names));ss=rng.integers(0,len(expected_seeds),len(expected_seeds))
  perseed=sums[:,gi].sum(axis=1)/counts[gi].sum()
  conditional.append(float(perseed.mean()));boot.append(float(perseed[ss].mean()))
 perseed=sums.sum(axis=1)/counts.sum()
 return {'n_items':918,'n_groups':len(group_names),'seeds':expected_seeds,'per_seed_difference':dict(zip(map(str,expected_seeds),map(float,perseed))), 'mean_difference':float(perseed.mean()),'paired_source_and_seed_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),'source_only_conditional_on_seeds_95ci':np.quantile(conditional,[.025,.975]).tolist(),'draws':draws,'limits':['Previously explored evaluation sets','One authorized training seed: source-cluster uncertainty only, no seed robustness claim','Intervals do not establish mechanism or novelty','Source groups must be provenance-verified before admission']}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--records',type=Path,required=True);ap.add_argument('--admission',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 admission=json.loads(a.admission.read_text())
 if not admission.get('scientific_training_admitted') or not admission.get('all_evaluation_cells_verified'):raise ValueError('Missing independent admission')
 rows=json.loads(a.records.read_text());result=analyze(rows,admission['expected_item_ids'],admission['seeds']);result['input_sha256']=hashlib.sha256(a.records.read_bytes()).hexdigest()
 a.output.write_text(json.dumps(result,indent=2)+'\n')
