"""Disposable randomized-label mixed-training feasibility profile. No scientific run."""
import sys,json,time,hashlib,os,subprocess
from pathlib import Path
P=Path('/payload'); O=Path('/data/mixed_random_order_v1/profile2'); O.mkdir(parents=True,exist_ok=False)
def write(name,obj):
 (O/name).write_text(json.dumps(obj,indent=2)+'\n')
started=time.monotonic()
sys.path.insert(0,str(P/'multimodal_social_intelligence/grounded_norm_sft/src'))
sys.path.insert(0,str(P/'final_study_20261120/scripts'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from grounded_norm_sft.runtime.model import set_determinism,delta_dispatch_inventory,assert_native_model,NativeForward,set_train_mode
from grounded_norm_sft.runtime.pins import verify_transformers,verify_imported_modeling_module
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.train import build_optimizer
from grounded_norm_sft.objective import vote_ce
from grounded_norm_sft.serializer import build_messages
from grounded_norm_sft.prompts import render_normbank_user,render_normlens_user
from videonorms_runtime import render_user
from h1_inputs import H1Inputs
from order_protocol import permutation,remap_votes
from grounded_norm_sft.interventions.native_adapters import native_site
from grounded_norm_sft.schedules import random_support,intervention_schedule,site_for_arm
from PIL import Image
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
pins=json.loads((P/'configs/runtime_pins.json').read_text())
verify_transformers(pins);verify_imported_modeling_module(pins)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA L40S'
set_determinism();delta_dispatch_inventory()
model=Qwen3_5ForConditionalGeneration.from_pretrained('/data/model',local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',use_safetensors=True,trust_remote_code=False)
assert_native_model(model)
for v in model.parameters():v.requires_grad_(False)
model.to('cuda');model,lora=apply_lora(model,17);set_train_mode(model)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
forward=NativeForward(model,'cuda'); data=H1Inputs(pins,P/'final_study_20261120/data/schedules/mixture_seed17.json')
params=[v for v in model.parameters() if v.requires_grad]; opt=build_optimizer(params)
assert all(v.dtype==torch.float32 for v in params)
sites={m.layer_idx:m for m in model.modules() if type(m) in (native.Qwen3_5Attention,native.Qwen3_5GatedDeltaNet)}
assert len(sites)==32
labels={'normbank':['D','E','F'],'normlens':['A','B','C'],'videonorms':['G','H']}

def serialize(task,key,update,ordinal):
 row=data.inputs[task][key]; letters=labels[task]
 order=permutation(17,task,key,update,ordinal,len(letters))
 if task=='normbank':user=render_normbank_user(row['setting'],row['behavior'],row['constraints'])
 elif task=='normlens':user=render_normlens_user(row['action'])
 else:user=render_user(row,'visual_text')
 lines=user.splitlines(); definition_indices=[i for i,line in enumerate(lines) if any(line.startswith(x+' = ') for x in letters)]
 assert len(definition_indices)==len(letters)
 definitions=[lines[i].split(' = ',1)[1] for i in definition_indices]
 for slot,i in enumerate(definition_indices):lines[i]=letters[slot]+' = '+definitions[order[slot]]
 user='\n'.join(lines)
 image=None
 if task!='normbank':
  with Image.open(data.images[(task,key)]) as im:image=im.convert('RGB')
 ser=(data.video if task=='videonorms' else data.standard)._encode(task,key,build_messages(user,image),image,letters,row['action'] if task=='normlens' else None,user,focus_offset=len('Proposed action: ') if task=='normlens' else 0)
 return ser,remap_votes(data.targets[task][key],order)

# Scan exact serialized sizes using only training inputs; no development/test labels.
longest={}; representative={}; count=0
for task in data.inputs:
 lengths=[]
 for key in data.inputs[task]:
  ser,q=serialize(task,key,0,0);lengths.append((len(ser.input_ids),key));count+=1
  if time.monotonic()-started>1500:raise TimeoutError('Profile input scan exceeded bounded allowance')
 lengths.sort();longest[task]=lengths[-1];representative[task]=lengths[len(lengths)//2]
 write('scan_progress.json',{'task':task,'count':count,'longest':longest,'representative':representative})
write('input_scan.json',{'count':count,'longest':longest,'representative':representative})
records=[]
for task in ['normbank','normlens','videonorms']:
 for arm in ['baseline','random']:
  for length_kind in ['representative','longest']:
   key=(longest if length_kind=='longest' else representative)[task][1]; ser,q=serialize(task,key,1,0)
   opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
   clean=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q)
   if arm=='random' and task!='normbank':
    (clean*.5).backward();del clean
    source=torch.zeros((1,len(ser.input_ids)),dtype=torch.bool,device='cuda');rows=torch.zeros_like(source)
    support=random_support(task+':'+key,len(ser.image_positions));source[0,[ser.image_positions[i] for i in support]]=True
    target_rows=ser.suffix_rows if task=='normlens' else [ser.final_prompt_row];rows[0,target_rows]=True
    site=19 if length_kind=='representative' else 18
    with native_site(sites[site],arm='H-R',source=source,rows=rows,eta=.5):
     pert=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q);(pert*.5).backward()
    del pert
   else:
    clean.backward();del clean
   assert all(v.grad is None or torch.isfinite(v.grad).all() for v in params)
   torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
   rec={'task':task,'arm':arm,'input':key,'kind':length_kind,'tokens':len(ser.input_ids),'seconds':time.monotonic()-t,'peak_bytes':torch.cuda.max_memory_allocated()};records.append(rec);write('timings.json',records);print(json.dumps(rec),flush=True)
# Not a full batch acceptance: explicitly retain this limitation.
write('receipt.json',{'status':'profile_complete_not_training_accepted','records':records,'elapsed_seconds':time.monotonic()-started,'hardware':{'gpu':torch.cuda.get_device_name(0),'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()},'limitations':['single-example full updates, not16-example accumulated updates','native eta0 and resume acceptance remain required','timings include mutated disposable parameters and are not scientific outcomes']})
