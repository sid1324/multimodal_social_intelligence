"""Disposable randomized-label mixed-training feasibility profile. No scientific run."""
import sys,json,time,hashlib,os,subprocess
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=[17,29,43],required=True);ap.add_argument('--arm',choices=['baseline','random'],required=True);ap.add_argument('--mode',choices=['accept','train'],required=True);ap.add_argument('--model-dir',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--admission',type=Path);ap.add_argument('--max-seconds',type=int,required=True)
args=ap.parse_args()
P=Path(__file__).resolve().parent;O=args.output;O.mkdir(parents=True,exist_ok=False)
if args.max_seconds<=0 or args.max_seconds>8*3600:raise ValueError('Invalid runtime bound')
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
from grounded_norm_sft.interventions.eta050 import validate_protocol
dose_spec=json.loads((P/"eta050_protocol.json").read_text())
for role in ['diagnostic','original_potency','user_approval']:dose_spec[role]['path']=str(P/'eta050_artifacts'/Path(dose_spec[role]['path']).name)
dose_protocol=validate_protocol(dose_spec)
from grounded_norm_sft.schedules import random_support,intervention_schedule,site_for_arm
from PIL import Image
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
pins=json.loads((P/'configs/runtime_pins.json').read_text())
verify_transformers(pins);verify_imported_modeling_module(pins)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0) in ('NVIDIA H100 80GB HBM3', 'NVIDIA H100 PCIe')
set_determinism();delta_dispatch_inventory()
def file_sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(8388608),b''):h.update(chunk)
 return h.hexdigest()
for name,expected in {**pins['model']['safetensors_shard_sha256'],'config.json':pins['model']['config_sha256']}.items():
 if file_sha(Path(args.model_dir)/name)!=expected:raise ValueError('Model weight identity mismatch '+name)
model=Qwen3_5ForConditionalGeneration.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager',use_safetensors=True,trust_remote_code=False)
assert_native_model(model)
for v in model.parameters():v.requires_grad_(False)
model.to('cuda');model,lora=apply_lora(model,args.seed);set_train_mode(model)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
forward=NativeForward(model,'cuda'); data=H1Inputs(pins,P/f'final_study_20261120/data/schedules/mixture_seed{args.seed}.json')
params=[v for v in model.parameters() if v.requires_grad]; opt=build_optimizer(params)
assert all(v.dtype==torch.float32 for v in params)
sites={m.layer_idx:m for m in model.modules() if type(m) in (native.Qwen3_5Attention,native.Qwen3_5GatedDeltaNet)}
assert len(sites)==32
labels={'normbank':['D','E','F'],'normlens':['A','B','C'],'videonorms':['G','H']}

def serialize(task,key,update,ordinal):
 row=data.inputs[task][key]; letters=labels[task]
 order=permutation(args.seed,task,key,update,ordinal,len(letters))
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


from h1_training import H1Trainer
from copy import deepcopy
from datetime import datetime,timezone
schedule=data.schedule
hardware={'gpu':torch.cuda.get_device_name(0),'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),'torch':torch.__version__}
identity={'seed':args.seed,'arm':args.arm,'data':data.contract,'hardware':hardware,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'eta':.5,'update_count':750,'label_protocol':'mixed_random_order_v1'}
digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();write('identity.json',identity)
named=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
initial={n:v.detach().cpu().clone() for n,v in named}
h=hashlib.sha256()
for name,tensor in sorted(initial.items()):h.update(name.encode());h.update(tensor.contiguous().numpy().tobytes())
write('initial_adapter.json',{'sha256':h.hexdigest(),'seed':args.seed,'tensors':len(initial)})
slots=intervention_schedule(sum(len(u['ids']) for u in schedule['units'] if u['task']!='normbank'))
offsets={};offset=0
for i,u in enumerate(schedule['units']):
 offsets[i]=offset
 if u['task']!='normbank':offset+=len(u['ids'])
class MatchedTrainer(H1Trainer):
 def backward_unit(self,unit):
  total=0.;task=unit['task'];update=unit.get('_original_update',self.next_update)
  for ordinal,key in enumerate(unit['ids']):
   ser,q=serialize(task,key,update,ordinal)
   loss=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q)
   if args.arm=='baseline' or task=='normbank':
    total+=float(loss.detach())/16;(loss/16).backward();del loss
   else:
    total+=float(loss.detach())/32;(loss/32).backward();del loss
    source=torch.zeros((1,len(ser.input_ids)),dtype=torch.bool,device='cuda');rr=torch.zeros_like(source)
    support=random_support(task+':'+key,len(ser.image_positions));source[0,[ser.image_positions[j] for j in support]]=True
    rr[0,ser.suffix_rows if task=='normlens' else [ser.final_prompt_row]]=True
    site,_=site_for_arm(slots[offsets[update]+ordinal],'H-R')
    with native_site(sites[site],arm='H-R',source=source,rows=rr,eta=.5,protocol=dose_protocol):
     loss=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q);total+=float(loss.detach())/32;(loss/32).backward();del loss
  return total
if args.mode=='accept':
 # Literal native eta-zero forward/gradient equivalence at both site families.
 parity=[]
 # The original independent native operator/gradient oracle on this GPU.
 from grounded_norm_sft.interventions.native_acceptance import operator_checks
 from grounded_norm_sft.interventions.pipeline import Budget
 captured={};handles=[]
 def capture(i):
  def hook(m,a,k):
   if i not in captured:captured[i]=(a,k)
  return hook
 for i in (0,3):handles.append(sites[i].register_forward_pre_hook(capture(i),with_kwargs=True))
 fixture,q=serialize('normlens',next(iter(data.inputs['normlens'])),0,0)
 try:
  with torch.no_grad():forward(fixture,grad=False)
 finally:
  for handle in handles:handle.remove()
 algebra=operator_checks(captured,sites,Budget(20,2),eta=.5,protocol=dose_protocol)
 write('native_operator_oracle.json',algebra)
 del captured

 for task in ['normlens','videonorms']:
  key=next(iter(data.inputs[task]));ser,q=serialize(task,key,0,0)
  for site in [19,18]:
   model.zero_grad(set_to_none=True)
   clean=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q);clean.backward()
   assert all(v.grad is not None and torch.isfinite(v.grad).all() for n,v in named)
   reference={n:v.grad.detach().cpu().clone() for n,v in named}
   model.zero_grad(set_to_none=True)
   support=random_support(task+':'+key,len(ser.image_positions));source=torch.zeros((1,len(ser.input_ids)),dtype=torch.bool,device='cuda');rr=torch.zeros_like(source)
   source[0,[ser.image_positions[j] for j in support]]=True;rr[0,ser.suffix_rows if task=='normlens' else [ser.final_prompt_row]]=True
   with native_site(sites[site],arm='H-R',source=source,rows=rr,eta=0):
    loss=vote_ce(forward(ser,grad=True),ser.answer_token_ids,q);loss.backward()
   assert all(v.grad is not None and torch.isfinite(v.grad).all() for n,v in named)
   error=max(float((reference[n]-v.grad.detach().cpu()).abs().max()) for n,v in named)
   if error>1e-6:raise ValueError('Eta-zero gradient parity failed')
   parity.append({'task':task,'site':site,'max_abs_gradient_difference':error})
 write('eta_zero_parity.json',parity)
 # Disposable full accumulated updates; never export these as trained checkpoints.
 scan=json.loads((P/'input_scan_reference.json').read_text())
 acceptance_schedule=deepcopy(schedule);acceptance_schedule['units']=[]
 for task in ['normbank','normlens','videonorms']:
  longest_key=scan['longest'][task][1]
  for require_longest in [False,True]:
   ix,u=next((ix,u) for ix,u in enumerate(schedule['units']) if u['task']==task and (not require_longest or longest_key in u['ids']))
   unit=deepcopy(u);unit['_original_update']=ix;acceptance_schedule['units'].append(unit)
 acceptance_schedule['steps']=len(acceptance_schedule['units'])
 trainer=MatchedTrainer(named,None,acceptance_schedule,data.inputs,data.targets)
 for i in range(6):
  torch.cuda.synchronize();t=time.monotonic();rec=trainer.run_update(i);torch.cuda.synchronize();rec['seconds']=time.monotonic()-t;rec['peak_memory_bytes']=torch.cuda.max_memory_allocated();write(f'update_{i}.json',rec)
 trainer.save_checkpoint(O/'acceptance_checkpoint.pt',input_digest=digest)
 expected={n:v.detach().cpu().clone() for n,v in named}
 restored=MatchedTrainer(named,None,acceptance_schedule,data.inputs,data.targets);restored.load_checkpoint(O/'acceptance_checkpoint.pt',input_digest=digest)
 assert restored.next_update==6 and all(torch.equal(expected[n],v.detach().cpu()) for n,v in named)
 # Verify optimizer state exactly, not merely successful deserialization.
 for key,state in trainer.optimizer.state_dict()['state'].items():
  for field,value in state.items():
   other=restored.optimizer.state_dict()['state'][key][field]
   assert torch.equal(value,other) if torch.is_tensor(value) else value==other
 write('receipt.json',{'status':'accumulated_update_resume_checks_passed','identity':identity,'not_full_training_admission':True,'eta_zero_gradient_parity_passed':True,'model_weights_hash_verified':True,'remaining_acceptance':['initial adapter pair equality','full workload budget admission','complete evaluation integration and throughput on this tier']})
else:
 if args.admission is None:raise ValueError('Verified staged training admission required')
 admission=json.loads(args.admission.read_text())
 if not admission.get('scientific_training_admitted'):raise ValueError('Not admitted')
 if admission['hardware']!=hardware or admission['source_sha256']!=identity['source_sha256'] or args.seed not in admission['seeds']:raise ValueError('Admission identity mismatch')
 if admission['initial_adapter_sha256']!=json.loads((O/'initial_adapter.json').read_text())['sha256']:raise ValueError('Initial adapter differs from accepted pair')
 if not all(admission.get(k) for k in ['eta_zero_gradient_parity_passed','full_batch_resume_passed','model_weights_hash_verified','training_budget_reserved']):raise ValueError('Missing acceptance proof')
 cutoff=datetime.fromisoformat(admission['compute_cutoff_utc'].replace('Z','+00:00'))
 if (cutoff-datetime.now(timezone.utc)).total_seconds()<args.max_seconds:raise ValueError('Too late for full bounded run')
 trainer=MatchedTrainer(named,None,schedule,data.inputs,data.targets);longest=60.
 with (O/'updates.jsonl').open('w') as log:
  while trainer.next_update<750:
   if time.monotonic()-started+max(120,longest*2)>args.max_seconds:break
   torch.cuda.synchronize();t=time.monotonic();rec=trainer.run_update(trainer.next_update);torch.cuda.synchronize();rec['seconds']=time.monotonic()-t;longest=max(longest,rec['seconds']);log.write(json.dumps(rec)+'\n');log.flush()
   if trainer.next_update%10==0:trainer.save_checkpoint(O/'checkpoint.pt',input_digest=digest)
 trainer.save_checkpoint(O/'checkpoint.pt',input_digest=digest)
 write('receipt.json',{'status':'complete' if trainer.next_update==750 else 'incomplete_time_bound','updates':trainer.next_update,'identity':identity,'elapsed_seconds':time.monotonic()-started})
 if trainer.next_update==750:
  model.save_pretrained(O/'adapter',safe_serialization=True)
