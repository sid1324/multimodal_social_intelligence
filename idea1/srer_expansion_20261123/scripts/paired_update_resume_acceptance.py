"""Disposable real-model auxiliary-gradient probe, never exports a trained model."""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
from replication_validation import validate_acceptance,validate_export,sha,write
S=Path(__file__).resolve().parents[1];W=S.parent;O=S/'paired_grounding_v1';c=json.loads((O/'profile_config.json').read_text());a=SimpleNamespace(**c)
for k in ['code_root','model_dir','processor_dir','acceptance_summary','adapter_dir','training_run']:setattr(a,k,Path(getattr(a,k)))
assert sha(O/'profile_pair.json')==c['pair_sha256'];assert sha(S/'scripts/paired_grounding_objective.py')==c['objective_sha256']
sys.path.insert(0,str(a.code_root/'src'))
from grounded_norm_sft.runtime.model import prepare_process_env,load_model,load_processor,set_determinism,set_train_mode
prepare_process_env();pins,accepted=validate_acceptance(a);report,saved,lineage=validate_export(a,pins)
import torch
from peft import PeftModel,get_peft_model_state_dict
from grounded_norm_sft.runtime.export import assert_adapter_equal,assert_native_source
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.data.images import decode_rgb,rgb_hash_of_image
from grounded_norm_sft.interventions.forward import NativeForward
from paired_grounding_objective import paired_grounding_loss
set_determinism();model,_=load_model(str(a.model_dir),pins);model=PeftModel.from_pretrained(model,str(a.adapter_dir),local_files_only=True,is_trainable=True,autocast_adapter_dtype=True);assert_adapter_equal(saved,get_peft_model_state_dict(model));assert_native_source(model)
params=[p for p in model.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==18112512;assert all(p.dtype==torch.float32 for p in params)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});set_train_mode(model)
processor,_=load_processor(str(a.processor_dir),pins,require_pin=True);serializer=Serializer(processor);rows=json.loads((O/'profile_pair.json').read_text());items=[]
for r in rows:
 image=decode_rgb(W/r['image_path']);assert sha(W/r['image_path']) in r['image_sha256_allowed'] and rgb_hash_of_image(image)==r['rgb_sha256'];items.append(serializer.normlens(r['id'],r['action'],image,text_only=False))
native=NativeForward(model,alignment_ids=c['alignment_ids']);native.bind({x.example_id:x for x in items});initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()};tick=time.monotonic()
with torch.no_grad():
 zz=[]
 for x in items:
  z,ids=native('normlens',x);zz.append(z[ids].float())
 loss,score=paired_grounding_loss(*zz,rows[0]['vote_probs'],rows[1]['vote_probs']);d=torch.tensor(rows[0]['vote_probs'],device=zz[0].device)-torch.tensor(rows[1]['vote_probs'],device=zz[0].device);coeff=-torch.sigmoid(-score)*d
# Exact first-order chain-rule decomposition avoids retaining two model graphs.
for n,x in enumerate(items):
 z,ids=native('normlens',x);term=((coeff if n==0 else -coeff).detach()*z[ids].float().log_softmax(-1)).sum();term.backward()

# Compare the sequential chain rule with a single autograd objective.
sequential=[None if p.grad is None else p.grad.detach().cpu().clone() for p in params]
model.zero_grad(set_to_none=True)
zs=[]
for x in items:
 z,ids=native('normlens',x);zs.append(z[ids].float())
joint_loss,_=paired_grounding_loss(*zs,rows[0]['vote_probs'],rows[1]['vote_probs'])
joint_loss.backward()
max_error=0.
for p,g in zip(params,sequential):
 assert p.grad is not None and g is not None
 actual=p.grad.detach().cpu()
 torch.testing.assert_close(actual,g,rtol=1e-5,atol=1e-6)
 max_error=max(max_error,float((actual-g).abs().max()))
del zs,joint_loss,sequential
# Disposable optimizer checkpoint/reload equivalence; no scientific export.
import copy
from grounded_norm_sft.constants import LR,ADAM_BETAS,ADAM_EPS,WEIGHT_DECAY,GRAD_CLIP
optimizer=torch.optim.AdamW(params,lr=LR,betas=ADAM_BETAS,eps=ADAM_EPS,weight_decay=WEIGHT_DECAY)
def pair_step():
 optimizer.zero_grad(set_to_none=True)
 with torch.no_grad():
  logits=[]
  for x in items:
   z,ids=native('normlens',x);logits.append(z[ids].float())
  loss,score=paired_grounding_loss(*logits,rows[0]['vote_probs'],rows[1]['vote_probs'])
  direction=torch.tensor(rows[0]['vote_probs'],device=score.device)-torch.tensor(rows[1]['vote_probs'],device=score.device)
  coefficient=-torch.sigmoid(-score)*direction
 for i,x in enumerate(items):
  z,ids=native('normlens',x)
  ((coefficient if i==0 else -coefficient).detach()*z[ids].float().log_softmax(-1)).sum().backward()
 for p in params:assert p.grad is not None and torch.isfinite(p.grad).all()
 torch.nn.utils.clip_grad_norm_(params,GRAD_CLIP,error_if_nonfinite=True)
 optimizer.step()
 return float(loss)
loss1=pair_step()
# Store actual optimizer state and weights on disk, then verify exact next-step replay.
outdir=S/'runs/paired_grounding_v1/update_resume_acceptance';outdir.mkdir(parents=True,exist_ok=False)
checkpoint={'weights':[p.detach().cpu().clone() for p in params],'optimizer':copy.deepcopy(optimizer.state_dict()),'cuda_rng':torch.cuda.get_rng_state_all(),'cpu_rng':torch.get_rng_state()}
torch.save(checkpoint,outdir/'disposable_checkpoint.pt')
loss2=pair_step();expected=[p.detach().cpu().clone() for p in params]
checkpoint=torch.load(outdir/'disposable_checkpoint.pt',map_location='cpu',weights_only=False)
with torch.no_grad():
 for p,w in zip(params,checkpoint['weights']):p.copy_(w)
optimizer.load_state_dict(checkpoint['optimizer']);torch.set_rng_state(checkpoint['cpu_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
replayed_loss=pair_step()
assert loss2==replayed_loss
for p,w in zip(params,expected):assert torch.equal(p.detach().cpu(),w)
out={'status':'passed_disposable_pair_update_resume','scientific_trained_artifact':False,'training_allowed':False,'scope':'One real training pair, joint/sequential gradient agreement and exact disposable optimizer reload replay; full integration and longest-window profiling still required','pair_sha256':c['pair_sha256'],'objective_sha256':c['objective_sha256'],'script_sha256':sha(__file__),'config_sha256':sha(O/'profile_config.json'),'gradient_rtol':1e-5,'gradient_atol':1e-6,'gradient_max_abs_error':max_error,'exact_checkpoint_replay':True,'loss_first':loss1,'loss_second':loss2,'seconds':time.monotonic()-tick,'checkpoint_sha256':sha(outdir/'disposable_checkpoint.pt')}
write(outdir/'summary.json',out);(outdir/'COMPLETE').write_text(sha(outdir/'summary.json')+'\n');print(json.dumps(out))
