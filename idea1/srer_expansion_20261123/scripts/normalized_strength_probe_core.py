"""Separate frozen development diagnostic; no accepted source or training change."""
import math

def scales(target,random):
 if any(not math.isfinite(x) or x<0 for x in [target,random]):raise ValueError('Invalid strengths')
 budget=min(target,random)
 return budget,budget/max(target,1e-12),budget/max(random,1e-12)

def run_item(model,item,support,assignment,alignment_ids,check_budget):
 import torch
 from grounded_norm_sft.interventions.forward import NativeForward
 from grounded_norm_sft.interventions.diagnostic_potency import diagnostic_site,parity_pass
 from grounded_norm_sft.interventions.potency import _answer
 if model.training or torch.is_grad_enabled() or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen no_grad required')
 native=NativeForward(model,alignment_ids=alignment_ids);native.bind({item.example_id:item})
 clean,ids=native(item.task,item);repeat,rids=native(item.task,item)
 if list(ids)!=list(rids) or not torch.equal(clean,repeat):raise ValueError('Repeat mismatch')
 result={'example_id':item.example_id,'clean':_answer(clean,ids),'families':{}}
 for family in ['FA','D']:
  module=native.sites[assignment[family+'_layer']];saved=[]
  handle=module.register_forward_hook(lambda m,args,out:saved.append((out[0] if isinstance(out,tuple) else out).detach().clone()))
  try:reference,_=native(item.task,item)
  finally:handle.remove()
  if len(saved)!=1:raise ValueError('Clean endpoint count')
  clean_site=saved[0];rows=torch.zeros((1,len(item.input_ids)),dtype=torch.bool,device=clean.device);rows[:,support['rows']]=True
  def run(selected,scale=1.,parity=False):
   check_budget();source=torch.zeros_like(rows)
   if selected:source[:,[support['patches'][i] for i in selected]]=True
   captured=[];calls=[]
   def blend(m,args,out):
    value=out[0] if isinstance(out,tuple) else out
    if scale==1:changed=value
    elif scale==0:changed=clean_site.clone()
    else:changed=torch.where(rows[...,None],(clean_site.float()+scale*(value.float()-clean_site.float())).to(value.dtype),value)
    captured.append(changed.detach().clone())
    return (changed,*out[1:]) if isinstance(out,tuple) else changed
   hook=module.register_forward_hook(blend)
   try:
    with diagnostic_site(module,source=source,rows=rows,parity=parity,counter=calls):logits,cids=native(item.task,item)
   finally:hook.remove()
   if len(calls)!=1 or len(captured)!=1 or list(ids)!=list(cids):raise ValueError('Execution identity')
   strength=float((captured[0][rows].float()-clean_site[rows].float()).norm()/clean_site[rows].float().norm().clamp_min(1e-12))
   return logits,captured[0],strength
  parity,site,_=run([],parity=True);lp=float((reference.float().log_softmax(-1)-parity.float().log_softmax(-1)).abs().max());rel=float((site.float()-clean_site.float()).norm()/clean_site.float().norm().clamp_min(1e-12))
  if not parity_pass(lp,rel,bool(reference.argmax()==parity.argmax())):raise ValueError('Native parity failed')
  zero,_,_=run(support['targeted'],scale=0.)
  if not torch.equal(zero,reference):raise ValueError('Zero-effect identity failed')
  tl,_,rt=run(support['targeted']);rl,_,rr=run(support['random']);budget,st,sr=scales(rt,rr)
  nt,_,at=run(support['targeted'],scale=st);nr,_,ar=run(support['random'],scale=sr)
  errors=[abs(at-budget)/max(budget,1e-12),abs(ar-budget)/max(budget,1e-12)]
  result['families'][family]={'budget':budget,'scale_target':st,'scale_random':sr,'effective_eta_target':.5*st,'effective_eta_random':.5*sr,'original_strengths':[rt,rr],'achieved_strengths':[at,ar],'relative_errors':errors,'within_caliper':all(e<=.1 for e in errors),'parity':{'max_logprob_difference':lp,'relative_output':rel},'grid':{k:_answer(v,ids,result['clean']) for k,v in [('targeted',tl),('original_random',rl),('normalized_targeted',nt),('normalized_random',nr)]}}
 return result
