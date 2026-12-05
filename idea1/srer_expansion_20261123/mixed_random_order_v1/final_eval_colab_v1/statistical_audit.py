"""Post-result sensitivity audit; no replacement of the preregistered endpoint."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
from scipy.stats import binomtest,t
P=Path(__file__).resolve().parent;f=P/'final_primary_records.json';rows=json.loads(f.read_text());assert len(rows)==918 and len({r['item_id'] for r in rows})==918
assert {r['seed'] for r in rows}=={17}
groups=collections.defaultdict(list)
for r in rows:groups[r['group_id']].append(r['random_correct']-r['baseline_correct'])
keys=sorted(groups);s=np.array([sum(groups[g]) for g in keys]);n=np.array([len(groups[g]) for g in keys]);G=len(keys);N=int(n.sum());estimate=float(s.sum()/N)
wins=sum(r['random_correct']>r['baseline_correct'] for r in rows);losses=sum(r['random_correct']<r['baseline_correct'] for r in rows)
# Exact cluster-wise label-swap distribution using dynamic programming.
# Conditional exchangeability of the two model labels within each source is required.
dist={0:1};nonzero=s[s!=0]
for value in nonzero:
 updated=collections.defaultdict(int)
 for v,count in dist.items():updated[v+int(value)]+=count;updated[v-int(value)]+=count
 dist=updated
obs=int(s.sum());den=2**len(nonzero);p2=sum(c for v,c in dist.items() if abs(v)>=abs(obs))/den;p1=sum(c for v,c in dist.items() if v>=obs)/den
# Item-weighted mean with source-cluster sandwich variance, finite-G correction.
u=s-estimate*n;se=float(np.sqrt(G/(G-1)*np.dot(u,u)/N**2));crit=float(t.ppf(.975,G-1))
rng=np.random.default_rng(20261128);boot=[]
for _ in range(500):
 ix=rng.integers(0,G,size=(200,G));boot.extend((s[ix].sum(1)/n[ix].sum(1)).tolist())
result={'scope':'Post-result sensitivity checks, primary remains two-sided95% source-cluster bootstrap','records_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'items':N,'groups':G,'group_size_max':int(n.max()),'nonzero_difference_groups':len(nonzero),'estimate':estimate,'wins':wins,'losses':losses,'exact_McNemar_item_independence_sensitivity':{'p_two_sided':float(binomtest(wins,wins+losses,.5).pvalue),'p_one_sided_posthoc_not_confirmatory':float(binomtest(wins,wins+losses,.5,alternative='greater').pvalue),'limitation':'Ignores dependence across items sharing a source; diagnostic only'},'exact_source_cluster_label_swap':{'p_two_sided':p2,'p_one_sided_posthoc_not_confirmatory':p1,'assumption':'Independent source groups and exchangeability of whole-model labels within source under the null; sensitivity, not a randomized treatment assignment'},'cluster_robust_mean_difference':{'SE':se,'ci95':[estimate-crit*se,estimate+crit*se],'p_two_sided':float(2*t.sf(abs(estimate/se),G-1))},'source_cluster_bootstrap_100000':{'ci95':np.quantile(boot,[.025,.975]).tolist(),'rng_seed':20261128},'interpretation':'All tests condition on the one trained seed. No independent-seed robustness; explored cohorts and posthoc tests cannot become pristine confirmation.'}
(P/'statistical_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
