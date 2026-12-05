"""Descriptive development control; require all192 fixed records before scoring."""
from pathlib import Path
import json,hashlib,math
P=Path(__file__).resolve().parent;D=P/'payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def analyze():
 rows=[json.loads(l) for l in (D/'inputs.jsonl').read_text().splitlines()];lookup={r['id']:r for r in rows};assert len(lookup)==32
 expected={(i,c) for i in lookup for c in ['correct','mismatched']};admitted={};hardware=None;source=None
 for arm in ['B1','H-T','H-R']:
  root=P/'results'/arm;cfg=json.loads((D/(arm+'.json')).read_text());ip=root/'identity.json';ident=json.loads(ip.read_text())
  assert ident['config_sha256']==sha(D/(arm+'.json')) and ident['protocol_sha256']==sha(D/'protocol.json') and ident['export_sha256']==cfg['export_sha256']
  assert ident['training']['arm']==arm
  if hardware is None:hardware=ident['hardware'];source=ident['source']
  assert ident['hardware']==hardware and ident['source']==source
  assert (root/'COMPLETE').read_text().strip()==sha(root/'summary.json')
  summary=json.loads((root/'summary.json').read_text());assert summary['status']=='complete' and summary['n']==64 and summary['arm']==arm
  rs=[json.loads(f.read_text()) for f in root.glob('*.json') if len(f.stem)==64];assert len(rs)==64
  assert {(r['id'],r['condition']) for r in rs}==expected
  data={}
  for r in rs:
   assert r['identity_sha256']==sha(ip) and r['group_id']==lookup[r['id']]['group_id']
   assert r['sheet_sha256']==lookup[r['id']]['views'][r['condition']]['sha256']
   lp=r['log_probs'];assert len(lp)==2 and all(math.isfinite(x) for x in lp) and abs(sum(math.exp(x) for x in lp)-1)<1e-5
   data[(r['id'],r['condition'])]=r
  for i in lookup:assert data[(i,'correct')]['prompt_sha256']==data[(i,'mismatched')]['prompt_sha256']
  admitted[arm]=data
 # Only after full admission access local development votes.
 gold={r['id']:r for r in map(json.loads,(P/'gold_LOCAL_ONLY.jsonl').read_text().splitlines())};assert set(gold)==set(lookup)
 result={}
 for arm,data in admitted.items():
  details=[]
  for i in lookup:
   q=gold[i]['vote_probs'];assert len(q)==2 and min(q)>=0 and abs(sum(q)-1)<1e-6
   nll={c:-sum(v*l for v,l in zip(q,data[(i,c)]['log_probs'])) for c in ['correct','mismatched']}
   prob_shift=abs(math.exp(data[(i,'correct')]['log_probs'][1])-math.exp(data[(i,'mismatched')]['log_probs'][1]))
   details.append({'id':i,'group':lookup[i]['group_id'],'donor_group':lookup[i]['views']['mismatched']['source_group'],'nll':nll,'mismatch_minus_correct':nll['mismatched']-nll['correct'],'absolute_probability_change':prob_shift})
  result[arm]={'mean_nll':{c:sum(r['nll'][c] for r in details)/32 for c in ['correct','mismatched']},'mean_mismatch_minus_correct':sum(r['mismatch_minus_correct'] for r in details)/32,'mean_absolute_probability_change':sum(r['absolute_probability_change'] for r in details)/32,'items':details}
 out={'scope':'Exposed-development image dependence, not evidence faithfulness or new-method efficacy','n':32,'original_groups':7,'no_independence_or_significance_claim':'Donors reused across sources; no naive example confidence intervals','hardware':hardware,'arms':result}
 (P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({a:{k:v for k,v in r.items() if k!='items'} for a,r in result.items()},indent=2))
if __name__=='__main__':analyze()
