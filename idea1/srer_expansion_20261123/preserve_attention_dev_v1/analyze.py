"""Fixed exploratory diagnostic; admit complete outputs before reading labels."""
from pathlib import Path
import json,hashlib,math,random,sys
from collections import defaultdict
P=Path(__file__).resolve().parent;D=P/'payload'
sys.path.insert(0,str(D));from selection import choose
sys.path.insert(0,str(P.parent/'scripts'));from transfer_statistics import percentile
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[json.loads(l) for l in (D/'inputs.jsonl').read_text().splitlines()];byid={r['id']:r for r in rows};assert len(byid)==32
root=P/'results/B1';ident=json.loads((root/'identity.json').read_text());cfg=json.loads((D/'B1.json').read_text())
assert ident['config_sha256']==sha(D/'B1.json') and ident['protocol_sha256']==sha(D/'protocol.json') and ident['export_sha256']==cfg['export_sha256']
assert ident['source']==json.loads((D/'accepted_port/configs/runtime_pins.json').read_text())['transformers']['modeling_qwen3_5_sha256']
assert (root/'COMPLETE').read_text().strip()==sha(root/'summary.json')
summary=json.loads((root/'summary.json').read_text());assert summary['n']==128 and summary['status']=='complete'
conditions=['clean','preserve_high','random','perturb_high']
records=[json.loads(f.read_text()) for f in root.glob('*.json') if len(f.stem)==64];assert len(records)==128
assert {(r['id'],r['condition']) for r in records}=={(i,c) for i in byid for c in conditions}
lookup={}
for r in records:
 assert r['identity_sha256']==sha(root/'identity.json') and r['group_id']==byid[r['id']]['group_id']
 assert r['sheet_sha256']==byid[r['id']]['views']['correct']['sha256']
 assert r['observer_exact'] is True and r['eta_zero_exact'] is True
 assert r['selected_patch_indices']==choose(r['attention_scores'],r['id']).get(r['condition'],[])
 lp=r['log_probs'];assert len(lp)==2 and all(math.isfinite(x) for x in lp) and abs(sum(math.exp(x) for x in lp)-1)<1e-5
 assert len(r['diagnostics'])==(0 if r['condition']=='clean' else 1)
 lookup[r['id'],r['condition']]=r
for i in byid:
 assert len({lookup[i,c]['prompt_sha256'] for c in conditions})==1
 assert all(lookup[i,c]['attention_scores']==lookup[i,'clean']['attention_scores'] for c in conditions)
gold={r['id']:r for r in map(json.loads,(P/'gold_LOCAL_ONLY.jsonl').read_text().splitlines())};assert set(gold)==set(byid)
items=[]
for i in byid:
 q=gold[i]['vote_probs'];assert len(q)==2 and min(q)>=0 and abs(sum(q)-1)<1e-6
 nll={c:-sum(v*l for v,l in zip(q,lookup[i,c]['log_probs'])) for c in conditions}
 items.append({'id':i,'group':byid[i]['group_id'],'nll':nll})
means={c:sum(r['nll'][c] for r in items)/32 for c in conditions}
contrasts={}
for a,b in [('preserve_high','random'),('preserve_high','clean'),('perturb_high','preserve_high')]:
 groups=defaultdict(list)
 for r in items:groups[r['group']].append(r['nll'][a]-r['nll'][b])
 vals=[(sum(v),len(v)) for _,v in sorted(groups.items())];rng=random.Random(20261126);draws=[]
 for _ in range(20000):
  sample=rng.choices(vals,k=len(vals));draws.append(sum(s for s,n in sample)/sum(n for s,n in sample))
 draws.sort();contrasts[a+'_minus_'+b]={'mean':means[a]-means[b],'descriptive_ci95':[percentile(draws,.025),percentile(draws,.975)]}
out={'scope':'Exploratory attention-surrogate inference perturbation; not causal evidence labels, training efficacy or novelty','n':32,'source_groups':len(groups),'means':means,'contrasts':contrasts,'fixed_development_gate_passed':means['preserve_high']<means['random'] and means['preserve_high']<=means['clean'],'gate_limit':'Passing is necessary not sufficient for training; nominal equal dose/count does not equal effective representation displacement. Seven clusters and prior development exposure limit inference.','hardware':ident['hardware'],'items':items}
(P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='items'},indent=2))
