"""Deterministic adjacent-BF16 rounding balanced against a label-free norm target."""
import numpy as np

def balanced(clean, changed, target):
 c=np.asarray(clean,dtype=np.float32);d=np.asarray(changed,dtype=np.float32)
 if c.shape!=d.shape or not np.isfinite(c).all() or not np.isfinite(d).all():raise ValueError('Invalid endpoints')
 delta=d.astype(np.float64)-c;denom=np.linalg.norm(c.astype(np.float64));nominal=np.linalg.norm(delta)/denom
 if not np.isfinite(target) or not 0<target<=nominal or denom<=0:raise ValueError('Invalid target')
 scale=target/nominal;ideal=(c.astype(np.float64)+scale*delta).astype(np.float32)
 bits=ideal.view(np.uint32);nearzero=(bits & np.uint32(0xffff0000));away=nearzero+np.uint32(0x10000)
 a=nearzero.view(np.float32);b=away.view(np.float32)
 # Clip both adjacent representable values to the original native endpoints.
 lower=np.minimum(c,d);upper=np.maximum(c,d)
 a=np.clip(a,lower,upper);b=np.clip(b,lower,upper)
 a2=(a.astype(np.float64)-c)**2;b2=(b.astype(np.float64)-c)**2
 low=np.where(a2<=b2,a,b);high=np.where(a2<=b2,b,a)
 low2=np.minimum(a2,b2);high2=np.maximum(a2,b2);increments=(high2-low2).ravel()
 desired=(target*denom)**2;total=float(low2.sum());choice=np.zeros(c.size,dtype=bool)
 # Largest increments first; accept only choices reducing distance to target.
 for ix in np.argsort(-increments,kind='stable'):
  inc=float(increments[ix])
  if abs(total+inc-desired)<abs(total-desired):choice[ix]=True;total+=inc
 out=np.where(choice.reshape(c.shape),high,low).astype(np.float32)
 actual=np.linalg.norm(out.astype(np.float64)-c)/denom
 change=out.astype(np.float64)-c;cosine=float(np.sum(change*delta)/(np.linalg.norm(change)*np.linalg.norm(delta))) if np.linalg.norm(change)>0 else 0.
 assert np.all(out>=lower) and np.all(out<=upper)
 assert np.all((out.view(np.uint32)&np.uint32(0xffff))==0)
 return out,{'scale':float(scale),'actual':float(actual),'target':float(target),'absolute_error':float(abs(actual-target)),'within_tolerance':bool(abs(actual-target)<=max(1e-5,.05*target)),'direction_cosine':cosine,'rounding':'adjacent BF16 norm-balanced; no labels; coordinatewise bounded by native endpoints'}
