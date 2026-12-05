"""Local-only scoring after complete matched admission. Never upload gold."""
from pathlib import Path
import json,hashlib,sys,random
from collections import defaultdict
P=Path(__file__).resolve().parent; S=P.parent
sys.path.insert(0,str(S/'scripts'))
from transfer_score import score
from record_contract import validate_record
from transfer_statistics import percentile

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def analyze():
 d=P/'payload'; expected=[json.loads(l) for l in (d/'inputs.jsonl').read_text().splitlines()]; byid={r['id']:r for r in expected}
 expected_source=json.loads((d/'accepted_port/configs/runtime_pins.json').read_text())['transformers']['modeling_qwen3_5_sha256']
 arms=['B1','H-T','H-R']; admitted={}; hardware=None; prompts={}
 for arm in arms:
  root=P/'results'/arm
  assert (root/'COMPLETE').read_text().strip()==sha(root/'summary.json')
  cfg=json.loads((d/(arm+'.json')).read_text()); ident=json.loads((root/'identity.json').read_text())
  assert ident['config_sha256']==sha(d/(arm+'.json')) and ident['protocol_sha256']==sha(d/'protocol.json')
  assert ident['export_sha256']==cfg['export_sha256']
  assert ident['source']==expected_source
  rows=[json.loads(f.read_text()) for f in root.glob('*.json') if len(f.stem)==64]
  assert len(rows)==1026 and {r['id'] for r in rows}==set(byid)
  for r in rows:
   assert r['arm']==arm and r['group_id']==byid[r['id']]['group_id'] and r['sheet_sha256']==byid[r['id']]['sheet_sha256']
   assert r['protocol_sha256']==sha(d/'protocol.json') and r['export_sha256']==cfg['export_sha256']
   if hardware is None:hardware=r['hardware']
   assert r['hardware']==hardware==ident['hardware']
   validate_record(r,byid[r['id']],arm,cfg['export_sha256'],sha(d/'protocol.json'))
   a,b=r['generation256'],r['generation1024']
   assert a['max_new_tokens']==256 and len(a['token_ids'])<=256
   assert b['token_ids'][:len(a['token_ids'])]==a['token_ids']
   assert r['long_rerun']==a['cap_hit']
   if not a['cap_hit']:assert a==b
   else:assert b['max_new_tokens']==1024 and len(b['token_ids'])<=1024
   if r['id'] in prompts:assert prompts[r['id']]==a['prompt_sha256']
   prompts[r['id']]=a['prompt_sha256'];assert b['prompt_sha256']==a['prompt_sha256']
  admitted[arm]=rows
 gold=[json.loads(l) for l in (S/'data/transfer_ego1853_gold.jsonl').read_text().splitlines() if json.loads(l)['id'] in byid]
 scores={}
 for arm,rows in admitted.items():
  for cap in [256,1024]:scores[(arm,cap)]=score('egonormia',gold,[{'id':r['id'],'generation':r['generation'+str(cap)]} for r in rows])
 means={f'{a}_{c}':{'iou':sum(r['score'] for r in rs)/1026,'invalid':sum(not r['parse_valid'] for r in rs)} for (a,c),rs in scores.items()}
 contrasts={}; indexed={k:{r['id']:r['score'] for r in rs} for k,rs in scores.items()}
 for control in ['B1','H-R']:
  ds={cap:{i:indexed[('H-T',cap)][i]-indexed[(control,cap)][i] for i in byid} for cap in [256,1024]}
  for name,values in [(f'HT_minus_{control}_256',ds[256]),(f'HT_minus_{control}_1024',ds[1024]),(f'gain_change_HT_minus_{control}',{i:ds[1024][i]-ds[256][i] for i in byid})]:
   groups=defaultdict(list)
   for i,v in values.items():groups[byid[i]['group_id']].append(v)
   totals=[(sum(v),len(v)) for _,v in sorted(groups.items())];rng=random.Random(20261126);draws=[]
   for _ in range(20000):
    sample=rng.choices(totals,k=len(totals));draws.append(sum(x for x,n in sample)/sum(n for x,n in sample))
   draws.sort();contrasts[name]={'point':sum(values.values())/1026,'ci99_1667_six_tests':[percentile(draws,.05/12),percentile(draws,1-.05/12)]}
 out={'scope':'Post-hoc matched Modal decoding sensitivity, one fixed seed; no historical score substitution or new-method efficacy','means':means,'contrasts':contrasts,'hardware':hardware,'n':1026,'groups':len({r['group_id'] for r in expected})}
 (P/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':analyze()
