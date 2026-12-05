"""Isolated development diagnostic; reuses sealed native endpoint code unchanged."""
import hashlib,random,math

def candidate_supports(example_id,family,patch_count,k):
 if not 0<k<=patch_count:raise ValueError('Invalid support cardinality')
 result=[]
 for j in range(8):
  seed=int.from_bytes(hashlib.sha256(f'srer-strength-candidate-v1:{example_id}:{family}:{j}'.encode()).digest()[:8],'big')
  result.append(sorted(random.Random(seed).sample(range(patch_count),k)))
 return result

def choose_match(target,candidates):
 if not math.isfinite(target) or target<0 or len(candidates)!=8 or any(not math.isfinite(x) or x<0 for x in candidates):raise ValueError('Invalid endpoint strengths')
 j=min(range(8),key=lambda i:(abs(candidates[i]-target),i))
 return {'candidate_index':j,'relative_error':abs(candidates[j]-target)/max(target,1e-12),'within_caliper':abs(candidates[j]-target)<=.1*max(target,1e-12)}

def run_item(model,item,support,assignment,alignment_ids,check_budget):
 import torch
 from grounded_norm_sft.interventions.forward import NativeForward
 from grounded_norm_sft.interventions.diagnostic_potency import diagnostic_site,parity_pass
 from grounded_norm_sft.interventions.potency import _answer
 if model.training or torch.is_grad_enabled() or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen eval/no_grad required')
 native=NativeForward(model,alignment_ids=alignment_ids);native.bind({item.example_id:item})
 clean,ids=native(item.task,item);repeat,rids=native(item.task,item)
 if list(ids)!=list(rids) or not torch.equal(clean,repeat):raise ValueError('Clean repeat not exact')
 answer=_answer(clean,ids);result={'example_id':item.example_id,'clean':answer,'families':{}}
 def probe(family,selected,parity=False):
  check_budget();source=torch.zeros((1,len(item.input_ids)),dtype=torch.bool,device=clean.device);rows=source.clone();rows[:,support['rows']]=True
  if selected:source[:,[support['patches'][i] for i in selected]]=True
  diagnostics=[];calls=[];outputs=[];module=native.sites[assignment[family+'_layer']]
  def capture(m,args,out):outputs.append((out[0] if isinstance(out,tuple) else out).detach().clone())
  handle=module.register_forward_hook(capture)
  try:
   with diagnostic_site(module,source=source,rows=rows,parity=parity,diagnostic=diagnostics.append,counter=calls):changed,cids=native(item.task,item)
  finally:handle.remove()
  if len(calls)!=1 or len(outputs)!=1 or list(cids)!=list(ids):raise ValueError('Invalid endpoint execution')
  return changed,diagnostics,outputs[0]
 for family in ['FA','D']:
  # Empty-source native reconstruction implements the zero-dose identity check.
  original=[];module=native.sites[assignment[family+'_layer']]
  handle=module.register_forward_hook(lambda m,args,out:original.append((out[0] if isinstance(out,tuple) else out).detach().clone()))
  try:ref,refids=native(item.task,item)
  finally:handle.remove()
  parity,_,site=probe(family,[],True)
  lp=float((ref.float().log_softmax(-1)-parity.float().log_softmax(-1)).abs().max())
  rel=float((original[0].float()-site.float()).norm()/original[0].float().norm().clamp_min(1e-12))
  if not parity_pass(lp,rel,bool(ref.argmax()==parity.argmax())):raise ValueError('Native zero-effect parity failed')
  grid={};strengths=[];candidates=candidate_supports(item.example_id,family,len(support['patches']),len(support['targeted']))
  for label,selected in [('targeted',support['targeted']),('original_random',support['random'])]+[(f'candidate_{j}',v) for j,v in enumerate(candidates)]:
   logits,diag,_=probe(family,selected)
   if len(diag)!=1:raise ValueError('Missing displacement evidence')
   norm=diag[0]['clean_output_norm']
   strength=diag[0]['displacement']*max(norm,1e-8)/max(norm,1e-12)
   grid[label]={'answer':_answer(logits,ids,answer),'endpoint':diag[0],'match_strength':strength,'support':selected}
   if label.startswith('candidate_'):strengths.append(strength)
  match=choose_match(grid['targeted']['match_strength'],strengths)
  result['families'][family]={'parity':{'max_logprob_difference':lp,'relative_output':rel},'grid':grid,'match':match,'selection_uses':'endpoint displacement only; labels/logits not used'}
 return result
