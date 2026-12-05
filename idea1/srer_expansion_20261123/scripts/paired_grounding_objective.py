"""Exploratory same-action, different-image contrast; independent of original SRER."""
def paired_grounding_loss(logits_a,logits_b,votes_a,votes_b):
 import torch
 if logits_a.shape!=logits_b.shape or logits_a.ndim!=1 or logits_a.numel()!=3:raise ValueError('Three matched answer logits required')
 q=torch.as_tensor(votes_a,device=logits_a.device,dtype=torch.float32);r=torch.as_tensor(votes_b,device=logits_a.device,dtype=torch.float32)
 if q.shape!=(3,) or r.shape!=(3,) or not torch.isfinite(q).all() or not torch.isfinite(r).all() or (q<0).any() or (r<0).any() or abs(float(q.sum())-1)>1e-6 or abs(float(r.sum())-1)>1e-6:raise ValueError('Invalid votes')
 a=logits_a.float().log_softmax(-1);b=logits_b.float().log_softmax(-1)
 score=((q-r)*(a-b)).sum();loss=torch.nn.functional.softplus(-score)
 if not torch.isfinite(loss):raise ValueError('Nonfinite contrast')
 return loss,score

def acceptance():
 import torch,json
 a=torch.tensor([.2,-.1,.4],requires_grad=True);b=torch.tensor([-.3,.7,.1],requires_grad=True);q=[1.,0.,0.];r=[0.,1.,0.]
 loss,score=paired_grounding_loss(a,b,q,r);ga,gb=torch.autograd.grad(loss,(a,b));d=torch.tensor(q)-torch.tensor(r);expected=-torch.sigmoid(-score.detach())*d
 torch.testing.assert_close(ga,expected);torch.testing.assert_close(gb,-expected)
 swapped,_=paired_grounding_loss(b,a,r,q);torch.testing.assert_close(loss,swapped)
 after,_=paired_grounding_loss(a-.01*ga,b-.01*gb,q,r);assert after<loss
 same,_=paired_grounding_loss(a,b,q,q);zero=torch.autograd.grad(same,(a,b));assert all(torch.count_nonzero(x)==0 for x in zero)
 out={'status':'passed','scope':'Synthetic CPU objective algebra only, not native GPU/training acceptance','loss_before':float(loss.detach()),'loss_after_gradient_step':float(after.detach()),'swap_symmetry':True,'equal_votes_zero_gradient':True,'analytic_gradient_match':True};print(json.dumps(out));return out
if __name__=='__main__':acceptance()
