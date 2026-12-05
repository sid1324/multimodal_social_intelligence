import torch
from balanced_rounding import balanced

def displacement(clean,changed):
 denominator=clean.double().norm()
 if not torch.isfinite(denominator) or denominator<=0:raise ValueError('Nonzero finite reference required')
 return float((changed.double()-clean.double()).norm()/denominator)

def match(clean,changed,target):
 if clean.dtype!=torch.bfloat16 or changed.dtype!=torch.bfloat16:raise ValueError('Expected BF16 endpoints')
 out,record=balanced(clean.float().cpu().numpy(),changed.float().cpu().numpy(),target)
 result=torch.from_numpy(out).to(device=clean.device,dtype=clean.dtype)
 assert abs(displacement(clean,result)-record['actual'])<1e-9
 assert torch.equal(result.float().cpu(),torch.from_numpy(out))
 return result,record

def self_test():
 torch.manual_seed(20261126)
 c=torch.randn(1,4096,device='cuda',dtype=torch.bfloat16)
 d=(c.float()+.01*torch.randn_like(c.float())).to(c.dtype)
 out,r=match(c,d,.8*displacement(c,d))
 assert out.dtype==c.dtype and r['within_tolerance']
 assert torch.equal(out,match(c,d,.8*displacement(c,d))[0])
 try:match(c,d,float('nan'))
 except ValueError:pass
 else:raise AssertionError('Invalid target accepted')
