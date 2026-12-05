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
summary=json.loads((root/'summary.json').read_text());assert summary['n']==96 and summary['status']=='complete'
conditions=['clean','preserve_matched','random_matched']
records=[json.loads(f.read_text()) for f in root.glob('*.json') if len(f.stem)==64];assert len(records)==96
assert {(r['id'],r['condition']) for r in records}=={(i,c) for i in byid for c in conditions}
lookup={}
for r in records:
 assert r['identity_sha256']==sha(root/'identity.json') and r['group_id']==byid[r['id']]['group_id']
 assert r['sheet_sha256']==byid[r['id']]['views']['correct']['sha256']
 assert r['observer_exact'] is True
 assert r['selected_patch_indices']==choose(r['attention_scores'],r['id']).get({'preserve_matched':'preserve_high','random_matched':'random'}.get(r['condition']),[])
 lp=r['log_probs'];assert len(lp)==2 and all(math.isfinite(x) for x in lp) and abs(sum(math.exp(x) for x in lp)-1)<1e-5
 assert r['pair_matching_passed'] is True
 assert ident['precision']=='FP32 separate diagnostic tier'
 if r['condition']!='clean':
  m=r['matching'];assert m['direction_cosine']>=.99999;assert m['within_tolerance'] is True and 0<=m['scale']<=1 and m['absolute_error']<=r['tolerance']
  assert abs(m['actual']-m['target'])<=r['tolerance']
 lookup[r['id'],r['condition']]=r
for i in byid:
 a=lookup[i,'preserve_matched'];b=lookup[i,'random_matched'];assert a['target']==b['target'] and abs(a['matching']['actual']-b['matching']['actual'])<=a['tolerance']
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
for a,b in [('preserve_matched','random_matched'),('preserve_matched','clean')]:
 groups=defaultdict(list)
 for r in items:groups[r['group']].append(r['nll'][a]-r['nll'][b])
 vals=[(sum(v),len(v)) for _,v in sorted(groups.items())];rng=random.Random(20261126);draws=[]
 for _ in range(20000):
  sample=rng.choices(vals,k=len(vals));draws.append(sum(s for s,n in sample)/sum(n for s,n in sample))
 draws.sort();contrasts[a+'_minus_'+b]={'mean':means[a]-means[b],'descriptive_ci95':[percentile(draws,.025),percentile(draws,.975)]}
out={'scope':'Exploratory strength-matched attention-surrogate inference perturbation; not causal evidence labels, training efficacy or novelty','n':32,'source_groups':len(groups),'means':means,'contrasts':contrasts,'fixed_development_gate_passed':means['preserve_matched']<means['random_matched'] and means['preserve_matched']<=means['clean'],'gate_limit':'Passing is necessary not sufficient for training; Actual final-row layer displacement matched per example; directions remain different. Seven clusters and prior development exposure limit inference.','hardware':ident['hardware'],'items':items}
(P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='items'},indent=2))
