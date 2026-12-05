"""Development-only matched-strength probe; strict existing export/runtime validation."""
import argparse,json,time,sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
from replication_validation import validate_acceptance,validate_export,sha,write
from visual_dependence_core import run_item
S=Path(__file__).resolve().parents[1];W=S.parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);args=ap.parse_args();c=json.loads(args.config.read_text());a=SimpleNamespace(**c)
 for k in ['code_root','model_dir','processor_dir','acceptance_summary','adapter_dir','training_run','inputs','output']:setattr(a,k,Path(getattr(a,k)))
 if not 300<=a.max_seconds<=3300:raise ValueError('Bounded profile required')
 for name,key in [('replication_validation.py','validation_module_sha256'),('visual_dependence_core.py','core_sha256')]:
  if sha(Path(__file__).with_name(name))!=c[key]:raise ValueError('Code identity changed')
 if sha(a.inputs)!=c['inputs_sha256']:raise ValueError('Input digest changed')
 protocol=S/'visual_dependence_v1/protocol.json'
 if sha(protocol)!=c['protocol_sha256']:raise ValueError('Protocol changed')
 fullids=json.loads(protocol.read_text())['selected_development_ids'];rows=json.loads(a.inputs.read_text());expected=fullids[:1] if c['mode']=='profile' else fullids
 if [r['id'] for r in rows]!=expected:raise ValueError('Unexpected fixed development cohort')
 sys.path.insert(0,str(a.code_root/'src'))
 from grounded_norm_sft.runtime.model import prepare_process_env,load_model,load_processor,set_determinism
 prepare_process_env();pins,acceptance=validate_acceptance(a);report,saved,lineage=validate_export(a,pins)
 from grounded_norm_sft.runtime.export import assert_adapter_equal,assert_native_source
 from grounded_norm_sft.serializer import Serializer
 from grounded_norm_sft.data.images import decode_rgb,rgb_hash_of_image
 from grounded_norm_sft.interventions.cache import provenance,read_record
 from peft import PeftModel,get_peft_model_state_dict
 import torch
 set_determinism();model,_=load_model(str(a.model_dir),pins);model=PeftModel.from_pretrained(model,str(a.adapter_dir),local_files_only=True,is_trainable=False,autocast_adapter_dtype=True)
 assert_adapter_equal(saved,get_peft_model_state_dict(model));assert_native_source(model)
 for p in model.parameters():p.requires_grad_(False)
 model.eval();processor,_=load_processor(str(a.processor_dir),pins,require_pin=True);serializer=Serializer(processor)
 identity={'config_sha256':sha(args.config),'script_sha256':sha(__file__),'core_sha256':c['core_sha256'],'protocol_sha256':c['protocol_sha256'],'export_sha256':c['export_sha256'],'acceptance_sha256':c['acceptance_sha256'],'source':acceptance['source_sha256'],'training':lineage,'mode':c['mode']}
 a.output.mkdir(parents=True,exist_ok=False);write(a.output/'identity.json',identity);results=[];start=time.monotonic();deadline=min(start+a.max_seconds,time.monotonic()+max(0,datetime(2026,11,25,16,42,tzinfo=timezone.utc).timestamp()-time.time()))
 def budget():
  if time.monotonic()+30>=deadline:raise TimeoutError('Fixed diagnostic budget reached')
 for r in rows:
  budget();image=decode_rgb(W/r['image_path'])
  if sha(W/r['image_path'])!=r['image_sha256'] or rgb_hash_of_image(image)!=r['rgb_sha256']:raise ValueError('Historical image changed')
  item=serializer.normlens(r['id'],r['action'],image,text_only=False)
  ref={'prompt_sha256':item.prompt_sha256,'num_tokens':len(item.input_ids),'num_visual_tokens':item.num_visual_tokens,'answer_token_ids':item.answer_token_ids}
  if ref!=r['reference']:raise ValueError('Historical serialization changed')
  from PIL import Image
  partner=json.loads(protocol.read_text())['mismatch_mapping'][r['id']]
  replacement=decode_rgb(W/partner['image_path'])
  if sha(W/partner['image_path'])!=partner['image_sha256'] or rgb_hash_of_image(replacement)!=partner['rgb_sha256']:raise ValueError('Replacement identity')
  blank=Image.new('RGB',image.size,(128,128,128))
  items={'clean':item,'mismatched':serializer.normlens(r['id'],r['action'],replacement,text_only=False),'blank':serializer.normlens(r['id'],r['action'],blank,text_only=False)}
  tick=time.monotonic()
  with torch.no_grad():result=run_item(model,items,c['alignment_ids'],budget)
  result['mismatched_source_id']=partner['id']
  result['seconds']=time.monotonic()-tick;write(a.output/(r['id']+'.json'),result);results.append(result)
 write(a.output/'summary.json',{'status':'complete','mode':c['mode'],'n':len(results),'total_seconds':time.monotonic()-start,'item_seconds':[r['seconds'] for r in results],'identity_sha256':sha(a.output/'identity.json'),'training_allowed':False});(a.output/'COMPLETE').write_text(sha(a.output/'summary.json')+'\n')
if __name__=='__main__':main()
