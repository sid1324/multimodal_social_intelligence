"""Frozen visual-dependence diagnostic; no training or intervention hooks."""
def run_item(model,items,alignment_ids,check_budget):
 import torch
 from grounded_norm_sft.interventions.forward import NativeForward
 from grounded_norm_sft.interventions.potency import _answer
 if model.training or torch.is_grad_enabled() or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen inference required')
 outputs={};clean=None;clean_ids=None
 for name,item in items.items():
  check_budget();native=NativeForward(model,alignment_ids=alignment_ids);native.bind({item.example_id:item});logits,ids=native(item.task,item)
  if name=='clean':
   repeat,rids=native(item.task,item)
   if not torch.equal(logits,repeat) or list(ids)!=list(rids):raise ValueError('Clean repeat mismatch')
   clean=_answer(logits,ids);clean_ids=list(ids)
  if list(ids)!=clean_ids:raise ValueError('Answer mapping differs')
  outputs[name]={'answer':_answer(logits,ids,clean),'prompt_sha256':item.prompt_sha256,'num_tokens':len(item.input_ids),'visual_tokens':item.num_visual_tokens}
 return {'example_id':items['clean'].example_id,'conditions':outputs,'clean_repeat_exact':True}
