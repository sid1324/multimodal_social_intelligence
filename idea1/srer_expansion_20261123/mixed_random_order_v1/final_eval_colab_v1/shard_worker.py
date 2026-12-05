import json,sys,time,hashlib,subprocess,math,argparse
ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True,choices=['baseline','random']);ap.add_argument('--profile',action='store_true');ap.add_argument('--shard',type=int,choices=[0,1,2],required=True);args=ap.parse_args()
from pathlib import Path
import os
R=Path(os.environ['SRER_RUN_ROOT']);P=R/'payload';E=R/'evaluation';O=E/('profile_'+args.arm if args.profile else 'results_'+args.arm+'_shard'+str(args.shard));O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'multimodal_social_intelligence/grounded_norm_sft/src'));sys.path.insert(0,str(E))
from grounded_norm_sft.runtime.model import prepare_process_env,load_processor,set_determinism,delta_dispatch_inventory,assert_native_model
prepare_process_env()
from grounded_norm_sft.runtime.pins import verify_transformers,verify_imported_modeling_module
pins=json.loads((P/'configs/runtime_pins.json').read_text());verify_transformers(pins);verify_imported_modeling_module(pins)
assert (R/'SETUP_COMPLETE.json').exists()
import torch
assert torch.cuda.get_device_name(0)=='NVIDIA L40S';set_determinism();delta_dispatch_inventory()
from transformers import Qwen3_5ForConditionalGeneration
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import Serializer,to_list
from grounded_norm_sft.prompts import render_ego_best,render_ego_justification
from PIL import Image
model=Qwen3_5ForConditionalGeneration.from_pretrained(str(R/'model'),local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',use_safetensors=True,trust_remote_code=False);assert_native_model(model)
for p in model.parameters():p.requires_grad_(False)
model.to('cuda')
from safetensors.torch import load_file
from peft import PeftModel,get_peft_model_state_dict
from grounded_norm_sft.runtime.export import assert_adapter_equal
adapter=E/'adapters'/args.arm
saved=load_file(str(adapter/'adapter_model.safetensors'))
assert len(saved)==304 and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in saved.values())
model=PeftModel.from_pretrained(model,str(adapter),local_files_only=True,is_trainable=False,autocast_adapter_dtype=True)
assert_adapter_equal(saved,get_peft_model_state_dict(model))
assert json.loads((adapter/'receipt.json').read_text())['updates']==750

for p in model.parameters():p.requires_grad_(False)
model.eval();base=model.get_base_model()
processor,processor_report=load_processor(str(P/'final_study_20261120/data/processor'),pins,require_pin=True);configure_ego_processor(processor);serializer=Serializer(processor,visual_range=(512,512))
term=processor_report['tokens']['assistant_turn_terminator']['id']
def write(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def score(ser,direct=False):
 prompt=list(ser.input_ids); seqs=[]
 for t in ('1','2','3','4','5'):
  full=list(to_list(processor.tokenizer(ser.expanded+t,add_special_tokens=False)['input_ids']))
  if full[:len(prompt)]!=prompt:raise ValueError('Candidate prompt prefix changed')
  suffix=full[len(prompt):]
  if not suffix or processor.tokenizer.decode(suffix)!=t:raise ValueError('Candidate tokenization mismatch')
  seqs.append(suffix+[term])
 inputs={k:v.to('cuda') if hasattr(v,'to') else v for k,v in ser.model_inputs.items()}
 sums=[]
 with torch.inference_mode():
  mm=None
  if 'pixel_values' in inputs and not direct:
   mm={'image':base.model.get_image_features(inputs['pixel_values'],inputs['image_grid_thw'],return_dict=True)}
  for seq in seqs:
   ids=torch.tensor([prompt+seq],device='cuda'); extra={'attention_mask':torch.ones_like(ids)}
   if 'mm_token_type_ids' in inputs:
    extra['mm_token_type_ids']=torch.cat([inputs['mm_token_type_ids'],torch.zeros((1,len(seq)),dtype=inputs['mm_token_type_ids'].dtype,device='cuda')],1)
   if 'image_grid_thw' in inputs:extra['image_grid_thw']=inputs['image_grid_thw']
   if direct and 'pixel_values' in inputs:extra['pixel_values']=inputs['pixel_values']
   else:extra['mm_encoder_outputs']=mm
   base.model.rope_deltas=None
   logits=model(input_ids=ids,use_cache=False,logits_to_keep=len(seq)+1,**extra).logits[0,:len(seq)]
   if not torch.isfinite(logits).all():raise ValueError('Nonfinite logits')
   lp=torch.log_softmax(logits.float(),-1)
   sums.append(sum(float(lp[k,t]) for k,t in enumerate(seq)))
 base.model.rope_deltas=None
 if sum(math.exp(v) for v in sums)>1.0001:raise ValueError('Completion mass invalid')
 return {'sum_logprobs':sums,'lengths':[len(x) for x in seqs],'mean_logprobs':[v/len(x) for v,x in zip(sums,seqs)],'candidate_tokens':seqs,'prompt_sha256':ser.prompt_sha256}

def user_text(row,action=None,text=False):
 s=render_ego_best(row['behaviors']) if action is None else render_ego_justification(row['behaviors'][action],row['justifications'])
 if text:
  s=s.replace('The image contains eight frames sampled across the pre-action video, in chronological order from left to right, then top to bottom. These frames depict a person in a given situation.','No visual input is provided. Judge from the options and general norms only.')
 return s+'\nFor this scoring task, output ONLY one integer from 1 to 5, with no explanation.\n'

from permutation_scoring import predict
audit=json.loads((E/'adapter_audit.json').read_text());assert hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()==audit[args.arm]['sha256']
identity={'arm':args.arm,'adapter_sha256':audit[args.arm]['sha256'],'inputs_sha256':hashlib.sha256((E/'inputs.json').read_bytes()).hexdigest(),'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__}
if (O/'identity.json').exists():assert json.loads((O/'identity.json').read_text())==identity
else:write(O/'identity.json',identity)
rows=json.loads((E/('profile_inputs.json' if args.profile else 'inputs.json')).read_text());timings=[];parity=None
if not args.profile:
 ranges=[(0,488),(488,703),(703,918)];lo,hi=ranges[args.shard];rows=rows[lo:hi]
for row in rows:
 if (O/(row['id']+'.json')).exists():
  old=json.loads((O/(row['id']+'.json')).read_text());assert old['id']==row['id'] and old['arm']==args.arm;predict(old['rotations']);continue
 path=E/'media'/(row['id']+'.png');assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sheet_sha256']
 with Image.open(path) as im:img=im.convert('RGB')
 rotations=[];start=time.monotonic()
 for rotation in range(5):
  order=[(j+rotation)%5 for j in range(5)];rr=dict(row,behaviors=[row['behaviors'][i] for i in order],justifications=[row['justifications'][i] for i in order]);scores=[]
  for action in (None,0,1,2,3,4):
   ser=serializer.ego('ego_best' if action is None else 'ego_justification',row['id'],user_text(rr,action),img,text_only=False);assert ser.num_visual_tokens==512
   result=score(ser)
   if parity is None:
    write(O/'engine_reference.json',{'rendered':ser.rendered,'input_ids':list(ser.input_ids),'image':str(path),'image_grid_thw':ser.model_inputs['image_grid_thw'].tolist(),'result':result,'terminator':term});
    direct=score(ser,True);repeat=score(ser);error=max(abs(a-b) for values in (direct,repeat) for a,b in zip(values['sum_logprobs'],result['sum_logprobs']));parity={'max_abs_error':error,'tolerance':.001};write(O/'parity.json',parity);assert error<=.001
   scores.append(result['mean_logprobs'])
  def normalize(v):
   z=max(v)+math.log(sum(math.exp(x-max(v)) for x in v));return [x-z for x in v]
  a=normalize(scores[0]);matrix=[[a[i]+x for x in normalize(scores[i+1])] for i in range(5)];rotations.append({'order':order,'joint_logprob':matrix})
  write(O/'progress.json',{'item':row['id'],'rotation_completed':rotation+1,'seconds':time.monotonic()-start})
 prediction=predict(rotations)
 write(O/(row['id']+'.json'),{'id':row['id'],'rotations':rotations,'prediction':prediction,'arm':args.arm})
 timings.append({'item':row['id'],'seconds_for_all5rotations':time.monotonic()-start});write(O/'timings.json',timings)
write(O/'COMPLETE.json',{'timings':timings,'native_parity':parity,'fresh_untrained_adapter':False,'arm':args.arm,'scientific_outcomes':False,'peak_memory':torch.cuda.max_memory_allocated()})
