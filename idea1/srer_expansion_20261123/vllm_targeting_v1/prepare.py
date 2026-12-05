"""CPU-only audit and outcome-independent engine cohort; never launches compute."""
import json, hashlib
from pathlib import Path
P=Path(__file__).resolve().parent; S=P.parent
read=lambda p: [json.loads(x) for x in p.read_text().splitlines() if x]
scores={a:{x['id']:x for x in read(S/'ego_source_disjoint_v1/analysis_v1'/f'{a}_scores.jsonl')} for a in ['B1','H-T','H-R']}
ids=sorted(scores['B1']); assert len(ids)==1026 and all(set(v)==set(ids) for v in scores.values())
report={'status':'descriptive audit of already exposed fixed results; no causal mediation or subgroup selection','n':len(ids),'means':{a:sum(x['score'] for x in v.values())/len(ids) for a,v in scores.items()},'contrasts':{}}
for control in ['B1','H-R']:
    ds=[scores['H-T'][i]['score']-scores[control][i]['score'] for i in ids]
    strata={}
    for i,d in zip(ids,ds):
        a,b=scores['H-T'][i],scores[control][i]
        k=f"target_valid={a['parse_valid']},control_valid={b['parse_valid']}"
        r=strata.setdefault(k,{'n':0,'sum_difference':0.});r['n']+=1;r['sum_difference']+=d
    for r in strata.values():r['full_cohort_contribution']=r['sum_difference']/len(ids)
    report['contrasts'][control]={'wins':sum(d>1e-12 for d in ds),'ties':sum(abs(d)<=1e-12 for d in ds),'losses':sum(d< -1e-12 for d in ds),'difference':sum(ds)/len(ids),'parse_strata':strata}
(P/'existing_targeting_audit.json').write_text(json.dumps(report,indent=2)+'\n')
rows=read(S/'data/transfer_ego400_inputs.jsonl')
# Select one example per source before hashing groups, independent of scores.
bygroup={}
for r in sorted(rows,key=lambda r:r['id']):bygroup.setdefault(r['id'].split('_')[0],r)
selected=[bygroup[g] for g in sorted(bygroup,key=lambda g:hashlib.sha256(('engine-targeting-v1|'+g).encode()).hexdigest())[:32]]
(P/'engine_inputs32.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in selected))
(P/'cohort.json').write_text(json.dumps({'ids':[r['id'] for r in selected],'selection':'one lexicographically first item per group, groups SHA256(engine-targeting-v1|group) ordered, first32','exposure':'Previously evaluated original400, engineering/diagnostic only, not fresh validation','input_sha256':hashlib.sha256((P/'engine_inputs32.jsonl').read_bytes()).hexdigest()},indent=2)+'\n')
print(json.dumps(report,indent=2))
