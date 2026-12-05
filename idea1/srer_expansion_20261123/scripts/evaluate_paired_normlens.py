"""Isolated follow-up: existing selected exports, frozen historical NormLens test."""
import argparse,json,time,hashlib,sys
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from replication_validation import validate_acceptance,validate_export,sha,write
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT.parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
 c=json.loads(args.config.read_text());a=SimpleNamespace(**c)
 for key in ['code_root','model_dir','processor_dir','acceptance_summary','adapter_dir','training_run','inputs','output']:setattr(a,key,Path(getattr(a,key)))
 if not 300<=a.max_seconds<=3600:raise ValueError('A bounded 5-60 minute cell required')
 remaining=min(a.max_seconds,datetime(2026,11,25,16,42,27,tzinfo=timezone.utc).timestamp()-time.time())
 if remaining<300:raise ValueError('Fixed inference cutoff reached')
 deadline=time.monotonic()+remaining
 if sha(Path(__file__).with_name('replication_validation.py'))!=c['validation_module_sha256']:raise ValueError('Validator changed')
 if sha(a.inputs)!=c['inputs_sha256']:raise ValueError('Cohort changed')
 rows=json.loads(a.inputs.read_text())
 preflight=c.get('mode')=='development_preflight'
 expected=4 if preflight else 291
 if len(rows)!=expected or len({r['id'] for r in rows})!=expected:raise ValueError('Wrong fixed cohort size')
 for r in rows:
  if set(r)!=({'id','action','image_path','image_sha256','rgb_sha256','reference'} | ({'reference_full_logprobs'} if preflight else set())):raise ValueError('Input schema/gold leak')
  if sha(WORK/r['image_path'])!=r['image_sha256']:raise ValueError('Image file changed')
 sys.path.insert(0,str(a.code_root/'src'))
 from grounded_norm_sft.runtime.model import prepare_process_env
 prepare_process_env();pins,acceptance=validate_acceptance(a);report,saved,train_identity=validate_export(a,pins)
 identity={'arm':a.arm,'seed':17,'dataset':'normlens_development_preflight_v1' if preflight else 'normlens_exposed291_replication_v1','inputs_sha256':c['inputs_sha256'],'acceptance_sha256':a.acceptance_sha256,'export_sha256':a.export_sha256,'script_sha256':sha(__file__),'validation_module_sha256':c['validation_module_sha256'],'training_identity':train_identity}
 a.output.mkdir(parents=True,exist_ok=True);ip=a.output/'identity.json'
 if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Resume identity changed')
 if not ip.exists():write(ip,identity)
 ih=sha(ip)
 from grounded_norm_sft.runtime.model import load_model,load_processor,NativeForward,set_determinism
 from grounded_norm_sft.runtime.export import assert_adapter_equal,assert_native_source
 from grounded_norm_sft.data.images import decode_rgb,rgb_hash_of_image
 from grounded_norm_sft.serializer import Serializer
 from peft import PeftModel,get_peft_model_state_dict
 import torch
 set_determinism();model,_=load_model(str(a.model_dir),pins)
 model=PeftModel.from_pretrained(model,str(a.adapter_dir),local_files_only=True,is_trainable=False,autocast_adapter_dtype=True)
 assert_adapter_equal(saved,get_peft_model_state_dict(model))
 if assert_native_source(model)['hooks']:raise ValueError('Intervention hooks active')
 model.eval();processor,_=load_processor(str(a.processor_dir),pins,require_pin=True);serializer=Serializer(processor);forward=NativeForward(model,'cuda');results=[]
 for r in rows:
  p=a.output/(r['id']+'.json')
  if p.exists():
   result=json.loads(p.read_text())
   if result['example_id']!=r['id'] or result['identity_sha256']!=ih:raise ValueError('Partial identity mismatch')
  else:
   if time.monotonic()+90>=deadline:write(a.output/'progress.json',{'status':'incomplete','completed':len(results),'expected':expected});return
   image=decode_rgb(WORK/r['image_path'])
   if rgb_hash_of_image(image)!=r['rgb_sha256']:raise ValueError('Historical RGB bytes changed')
   ser=serializer.normlens(r['id'],r['action'],image,text_only=False)
   ref={'prompt_sha256':ser.prompt_sha256,'num_tokens':len(ser.input_ids),'num_visual_tokens':ser.num_visual_tokens,'answer_token_ids':ser.answer_token_ids}
   if ref!=r['reference']:raise ValueError('Historical serialized input mismatch: '+r['id'])
   with torch.no_grad():logits=forward(ser,grad=False);lp=torch.log_softmax(logits.float(),dim=-1)[list(ser.answer_token_ids)]
   if not torch.isfinite(lp).all():raise ValueError('Nonfinite answer probabilities')
   drift={}
   if preflight:
    with torch.no_grad():repeat=torch.log_softmax(forward(ser,grad=False).float(),dim=-1)[list(ser.answer_token_ids)]
    same_run=float(torch.max(torch.abs(repeat-lp)))
    if same_run>report['tolerance']:raise ValueError('Same-runtime repeat exceeds sealed export tolerance')
    drift={'same_run_max_abs':same_run,'sealed_tolerance':report['tolerance'],'versus_AWS_max_abs':max(abs(x-y) for x,y in zip(lp.cpu().tolist(),r['reference_full_logprobs']))}
   result={'schema':'normlens_pred_v1','example_id':r['id'],'arm':a.arm,'seed':17,'condition':'image','full_logprobs':lp.cpu().tolist(),'serializer':ref,'identity_sha256':ih,'development_drift':drift};write(p,result)
  results.append(result)
 pred=a.output/'predictions.jsonl';content=''.join(json.dumps(r,sort_keys=True)+'\n' for r in results)
 if pred.exists() and pred.read_text()!=content:raise ValueError('Final predictions conflict')
 pred.write_text(content);write(a.output/'progress.json',{'status':'complete','completed':expected,'expected':expected,'predictions_sha256':sha(pred)})
if __name__=='__main__':main()
