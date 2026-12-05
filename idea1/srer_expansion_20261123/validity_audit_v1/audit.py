"""Descriptive frozen-output audit. Never repairs or changes official scores."""
from pathlib import Path
import json,tarfile,hashlib,sys,collections,statistics
P=Path(__file__).resolve().parent;S=P.parent
sys.path.insert(0,str(S/'modal_attention_v1/payload/accepted_port/src'))
from grounded_norm_sft.ego.parsers import parse_sensible
arms=('B1','H-T','H-R');data={a:{} for a in arms}
scores={a:{r['id']:r for r in map(json.loads,(S/'ego_source_disjoint_v1/analysis_v1'/f'{a}_scores.jsonl').read_text().splitlines())} for a in arms}
archives={}
for f in sorted((S/'ego_source_disjoint_v1').glob('batch??_results.tar.gz')):
 archives[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 with tarfile.open(f) as t:
  for m in t:
   path=Path(m.name)
   if not m.isfile() or len(path.stem)!=64 or path.parent.name not in arms:continue
   r=json.load(t.extractfile(m))
   if 'generation' not in r:continue
   a=path.parent.name;assert r['id'] not in data[a]
   assert hashlib.sha256(r['id'].encode()).hexdigest()==path.stem
   parsed=parse_sensible(r['generation']['raw']);score=scores[a][r['id']]
   assert parsed.valid==score['parse_valid'] and parsed.reason==score['parse_reason']
   data[a][r['id']]=r
assert len(archives)==9
for a in arms:assert set(data[a])==set(scores[a]) and len(data[a])==1026
out={'scope':'Descriptive post-hoc audit; original scores unchanged; no causal attribution','archives':archives,'arms':{},'contrasts':{}}
invalid=[]
for a in arms:
 rows=list(data[a].values());bad=[r for r in rows if not scores[a][r['id']]['parse_valid']]
 def lengths(rs):
  ns=sorted(r['generation']['gen_len'] for r in rs)
  return {'mean':statistics.mean(ns),'median':statistics.median(ns),'min':min(ns),'max':max(ns)}
 out['arms'][a]={'n':len(rows),'valid':len(rows)-len(bad),'invalid':len(bad),'invalid_cap_hit':sum(r['generation']['cap_hit'] for r in bad),'invalid_eos':sum(r['generation']['eos'] for r in bad),'all_cap_hit':sum(r['generation']['cap_hit'] for r in rows),'invalid_reasons':dict(collections.Counter(scores[a][r['id']]['parse_reason'] for r in bad)),'all_lengths':lengths(rows),'invalid_lengths':lengths(bad)}
 for r in bad:invalid.append({'arm':a,'id':r['id'],'generation':r['generation'],'parse_reason':scores[a][r['id']]['parse_reason']})
for ctrl in ('B1','H-R'):
 strata={}
 for i,r in scores['H-T'].items():
  b=scores[ctrl][i];key=f"HT_valid={r['parse_valid']},control_valid={b['parse_valid']}"
  v=strata.setdefault(key,{'n':0,'sum_difference':0.0});v['n']+=1;v['sum_difference']+=r['score']-b['score']
 for v in strata.values():v['cohort_contribution']=v['sum_difference']/1026;v['within_stratum_mean_difference']=v['sum_difference']/v['n']
 out['contrasts']['H-T minus '+ctrl]=strata
out['interpretation_limits']=['Cap-hit is an observed termination condition, not proof of a correct latent answer.','Both-valid strata condition on model outcomes and are descriptive, not an unbiased new primary test.','A length/prompt intervention requires the same prospectively fixed policy for all arms; original frozen scores remain unchanged.']
(P/'invalid_outputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in invalid))
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='archives'},indent=2))
