import json,hashlib,sys,argparse
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R));sys.path.insert(0,str(R.parent/'completion_control_v1/payload/accepted_port/src'))
from scoring import recipe,matrix
from grounded_norm_sft.ego.parsers import parse_action
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);a=p.parse_args();f=json.loads((F/'freeze.json').read_text());gen={};score={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for cell in f['cells']:
 name=str(cell['cell']);folder=a.cache/name;assert (folder/'COMPLETE').read_text().strip()==sha(folder/'summary.json');assert json.loads((folder/'summary.json').read_text())['n_records']==len(cell['ids'])
 config=json.loads((F/'payload'/f'{name}.json').read_text());expected=sha(F/'payload'/f'{name}_protocol.json');got=set()
 for p in folder.glob('*.json'):
  d=json.loads(p.read_text())
  if 'id' not in d:continue
  assert d['id'] in cell['ids'] and d['id'] not in got;got.add(d['id']);assert d['protocol_sha256']==expected and d['export_sha256']==config['export_sha256'] and d['arm']==cell['arm']
  if cell['mode']=='generate':assert d['id'] not in gen;gen[d['id']]=d
  else:matrix(d);assert (d['id'],d['arm']) not in score;score[d['id'],d['arm']]=d
 assert got==set(cell['ids'])
ids=f['ids'];assert set(gen)==set(ids) and set(score)=={(i,arm) for i in ids for arm in ['B1','H-R']}
assert len({json.dumps(d['hardware'],sort_keys=True) for d in list(gen.values())+list(score.values())})==1
assert all(d['hardware']['name']=='NVIDIA H200' for d in gen.values())
gold={d['id']:d for d in map(json.loads,(R.parent/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())};rows=[];invalid=0
for i in ids:
 d=gen[i];assert d['group_id']==gold[i]['group_id'];a=parse_action(d['best']['raw']);j=parse_action(d['justification']['raw']) if d['justification'] else None;g=gold[i]['correct_idx'];valid=a.valid and j is not None and j.valid;invalid+=not valid
 rows.append([valid and (a.index,j.index)==(g,g)]+[recipe([score[i,arm]],joint=joint)==(g,g) for arm in ['B1','H-R'] for joint in [False,True]])
arr=np.array(rows,float);keys=sorted({gold[i]['group_id'] for i in ids});sums=np.array([arr[[gold[i]['group_id']==k for i in ids]].sum(0) for k in keys]);sizes=np.array([sum(gold[i]['group_id']==k for i in ids) for k in keys]);C=np.array([[1,-1,0,0,0],[-1,0,0,1,0],[-1,0,0,0,1]]).T;rng=np.random.default_rng(20261127);bs=[]
for _ in range(100):
 ix=rng.integers(0,len(keys),(200,len(keys)));bs.append((sums[ix].sum(1)/sizes[ix].sum(1)[:,None])@C)
bs=np.concatenate(bs)
out={'scope':'separate matched H200 hardware audit; exposed518 cases, not independent confirmation','n':len(ids),'accuracy':dict(zip(['B1_generation1024','B1_scored_seq','B1_scored_joint','HR_scored_seq','HR_scored_joint'],arr.mean(0).tolist())),'invalid_generation_items':int(invalid),'contrasts':{n:{'difference':float((arr.mean(0)@C)[k]),'ci98_33_family_only':np.quantile(bs[:,k],[.05/6,1-.05/6]).tolist()} for k,n in enumerate(['B1_generation_minus_scored','HR_seq_minus_B1_generation','HR_joint_minus_B1_generation'])},'hardware':next(iter(gen.values()))['hardware']}
(F/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
