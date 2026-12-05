import json,sys,hashlib,argparse,runpy,contextlib,io
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R))
from scoring import recipe,matrix
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
f=json.loads((F/'freeze.json').read_text());new={}
for p in a.cache.rglob('*.json'):
 d=json.loads(p.read_text())
 if 'scores' not in d:continue
 assert d['arm']=='MIXED' and d['condition']=='clean' and d['protocol_sha256']==sha(F/'payload/protocol.json')
 assert d['id'] not in new;matrix(d);new[d['id']]=d
assert set(new)==set(f['full_ids'])
sys.argv=['analyze.py','--cache',str(R/'screen_b_full_v1/download/outputs')]
with contextlib.redirect_stdout(io.StringIO()):base=runpy.run_path(str(R/'screen_b_full_v1/analyze.py'))
cache=base['cache'];gold=base['gold']
for i,d in new.items():
 assert d['hardware']==cache[i,'B1']['hardware'];assert d['group_id']==gold[i]['group_id'];cache[i,'MIXED']=d
assert len({d['export_sha256'] for d in new.values()})==1
ids=f['full_ids']; methods=[(arm,j) for arm in ['B1','MIXED','H-R'] for j in [False,True]]
arr=np.array([[recipe([cache[i,arm]],joint=j)==(gold[i]['correct_idx'],)*2 for arm,j in methods] for i in ids],float)
keys=sorted({gold[i]['group_id'] for i in ids});sums=np.array([arr[[gold[i]['group_id']==k for i in ids]].sum(0) for k in keys]);sizes=np.array([sum(gold[i]['group_id']==k for i in ids) for k in keys]);rng=np.random.default_rng(20261127)
C=np.array([[-1,0,1,0,0,0],[0,0,1,0,-1,0],[0,-1,0,1,0,0],[0,0,0,1,0,-1]]).T
bs=[]
for _ in range(100):
 ix=rng.integers(0,len(keys),(200,len(keys)));bs.append((sums[ix].sum(1)/sizes[ix].sum(1)[:,None])@C)
bs=np.concatenate(bs);names=['MIXED-B1_seq','MIXED-HR_seq','MIXED-B1_joint','MIXED-HR_joint']
out={'scope':'post-screen exploratory mixed-SFT comparator audit','n':len(ids),'accuracy':{arm+('_joint' if j else '_seq'):float(arr[:,k].mean()) for k,(arm,j) in enumerate(methods)},'contrasts':{n:{'difference':float((arr.mean(0)@C)[k]),'ci95_descriptive':np.quantile(bs[:,k],[.025,.975]).tolist(),'ci98_75_four_contrast_family_only':np.quantile(bs[:,k],[.00625,.99375]).tolist()} for k,n in enumerate(names)},'not_independent_confirmation':True}
(F/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
