import json,sys,hashlib,argparse,runpy,io,contextlib
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R));sys.path.insert(0,str(R.parent/'completion_control_v1/payload/accepted_port/src'))
from scoring import recipe
from grounded_norm_sft.ego.parsers import parse_action
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);args=p.parse_args()
f=json.loads((F/'freeze.json').read_text());records={};digest=hashlib.sha256((F/'payload/protocol.json').read_bytes()).hexdigest()
for p in args.cache.rglob('*.json'):
 d=json.loads(p.read_text())
 if 'best' not in d:continue
 assert d['id'] not in records and d['arm']=='B1' and d['protocol_sha256']==digest;records[d['id']]=d
assert set(records)==set(f['full_ids'])
sys.argv=['analyze.py','--cache',str(R/'screen_b_full_v1/download/outputs')]
with contextlib.redirect_stdout(io.StringIO()):b=runpy.run_path(str(R/'screen_b_full_v1/analyze.py'))
gold=b['gold'];cache=b['cache'];ids=f['full_ids'];arr=[];invalid=0;caps=0
for i in ids:
 d=records[i];assert d['hardware']==cache[i,'B1']['hardware'] and d['export_sha256']==cache[i,'B1']['export_sha256'];assert d['group_id']==gold[i]['group_id']
 a=parse_action(d['best']['raw']);j=parse_action(d['justification']['raw']) if d['justification'] else None
 invalid+=not a.valid or j is None or not j.valid;caps+=int(d['best']['cap_hit'])+int(bool(d['justification'] and d['justification']['cap_hit']))
 g=gold[i]['correct_idx'];arr.append([a.valid and j is not None and j.valid and (a.index,j.index)==(g,g),recipe([cache[i,'B1']])==(g,g),recipe([cache[i,'H-R']])==(g,g),recipe([cache[i,'H-R']],joint=True)==(g,g)])
arr=np.array(arr,float);keys=sorted({gold[i]['group_id'] for i in ids});sums=np.array([arr[[gold[i]['group_id']==k for i in ids]].sum(0) for k in keys]);sizes=np.array([sum(gold[i]['group_id']==k for i in ids) for k in keys]);C=np.array([[1,-1,0,0],[-1,0,1,0],[-1,0,0,1]]).T;rng=np.random.default_rng(20261127);bs=[]
for _ in range(100):
 ix=rng.integers(0,len(keys),(200,len(keys)));bs.append((sums[ix].sum(1)/sizes[ix].sum(1)[:,None])@C)
bs=np.concatenate(bs)
out={'scope':'post-screen exploratory matched free generation vs option scoring; original rendering lacks additional scoring-only instruction','n':len(ids),'accuracy':dict(zip(['B1_generation1024','B1_scored_sequential','HR_scored_sequential','HR_scored_joint'],arr.mean(0).tolist())),'invalid_items':int(invalid),'cap_hit_calls':caps,'contrasts':{name:{'difference':float((arr.mean(0)@C)[k]),'ci98_33_three_contrast_family_only':np.quantile(bs[:,k],[.05/6,1-.05/6]).tolist()} for k,name in enumerate(['generation_minus_B1_scored','HR_sequential_minus_B1_generation','HR_joint_minus_B1_generation'])},'not_independent_confirmation':True}
(F/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
