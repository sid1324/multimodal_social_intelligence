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
nonzero=0;norm2=0.
for p in params:
 if p.grad is not None:
  assert torch.isfinite(p.grad).all();nonzero+=int(torch.count_nonzero(p.grad));norm2+=float(p.grad.float().square().sum())
assert nonzero>0 and norm2>0
assert_adapter_equal(initial,get_peft_model_state_dict(model))
out={'status':'native_auxiliary_gradient_probe_passed','scientific_trained_artifact':False,'training_allowed':False,'scope':'One real training pair at existing H-T export; no optimizer step; not full training/resume acceptance','pair_sha256':c['pair_sha256'],'objective_sha256':c['objective_sha256'],'script_sha256':sha(__file__),'config_sha256':sha(O/'profile_config.json'),'loss':float(loss),'score':float(score),'finite_gradient_norm':norm2**.5,'nonzero_gradient_elements':nonzero,'trainable_parameters':sum(p.numel() for p in params),'seconds':time.monotonic()-tick,'adapter_unchanged':True};outdir=S/'runs/paired_grounding_v1/profile_attempt2';outdir.mkdir(parents=True,exist_ok=False);write(outdir/'summary.json',out);(outdir/'COMPLETE').write_text(sha(outdir/'summary.json')+'\n');print(json.dumps(out))
