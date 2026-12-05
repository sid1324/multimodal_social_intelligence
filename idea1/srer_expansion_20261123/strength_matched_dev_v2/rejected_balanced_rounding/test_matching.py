from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path(__file__).parent/'payload'))
from balanced_rounding import balanced

def bf16(x):
 b=np.asarray(x,dtype=np.float32).view(np.uint32);return ((b+np.uint32(0x7fff)+((b>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
rng=np.random.default_rng(20261126);checks=[]
for magnitude in [.01,1.,100.]:
 for noise in [.001,.003,.01,.1]:
  for rep in range(5):
   c=bf16(rng.normal(size=(1,4096))*magnitude)
   ds=[bf16(c+rng.normal(size=c.shape)*noise*magnitude*k) for k in [1,6]]
   target=.8*min(np.linalg.norm(d.astype('float64')-c)/np.linalg.norm(c.astype('float64')) for d in ds)
   pairs=[balanced(c,d,target) for d in ds]
   for d,(out,r) in zip(ds,pairs):
    assert r['within_tolerance'];assert np.array_equal(out,balanced(c,d,target)[0]);assert np.all(out>=np.minimum(c,d)) and np.all(out<=np.maximum(c,d))
   assert abs(pairs[0][1]['actual']-pairs[1][1]['actual'])<=max(1e-5,.05*target)
   checks.append([p[1]['direction_cosine'] for p in pairs])
for bad in [float('nan'),-1.,0.,10.]:
 try:balanced(c,ds[0],bad)
 except ValueError:pass
 else:raise AssertionError('Invalid target accepted')
print(json.dumps({'synthetic_pairs':len(checks),'passed':True,'min_direction_cosine':np.min(checks),'local_gpu_test':False}))
