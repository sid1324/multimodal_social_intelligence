"""Read-only native attention observer on selected SRER exports. No generation/training."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
from replication_validation import validate_acceptance,validate_export,sha,write
from attention_coverage_metrics import metrics
S=Path(__file__).resolve().parents[1];W=S.parent
p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);args=p.parse_args()
c=json.loads(args.config.read_text());a=SimpleNamespace(**c)
for k in ['code_root','model_dir','processor_dir','acceptance_summary','adapter_dir','training_run','inputs','output']:setattr(a,k,Path(getattr(a,k)))
for f,h in c['observer_hashes'].items():
    if sha(S/'scripts'/f)!=h:raise ValueError('Observer source changed')
if sha(a.inputs)!=c['inputs_sha256']:raise ValueError('Inputs changed')
protocol=S/'attention_coverage_aws_v1/protocol.json'
if sha(protocol)!=c['protocol_sha256']:raise ValueError('Protocol changed')
rows=[json.loads(x) for x in a.inputs.read_text().splitlines()]
if [r['id'] for r in rows]!=json.loads(protocol.read_text())['ids']:raise ValueError('Fixed cohort changed')
sys.path.insert(0,str(a.code_root/'src'))
from grounded_norm_sft.runtime.model import prepare_process_env,load_model,load_processor,set_determinism
prepare_process_env();pins,acceptance=validate_acceptance(a);report,saved,lineage=validate_export(a,pins)
from grounded_norm_sft.runtime.export import assert_adapter_equal,assert_native_source
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.prompts import render_ego_sensible
from peft import PeftModel,get_peft_model_state_dict
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from PIL import Image
import torch
set_determinism();model,_=load_model(str(a.model_dir),pins)
model=PeftModel.from_pretrained(model,str(a.adapter_dir),local_files_only=True,is_trainable=False,autocast_adapter_dtype=True)
assert_adapter_equal(saved,get_peft_model_state_dict(model))
if assert_native_source(model)['hooks']:raise ValueError('Unexpected model hooks')
for param in model.parameters():param.requires_grad_(False)
model.eval();processor,_=load_processor(str(a.processor_dir),pins,require_pin=True);configure_ego_processor(processor)
serializer=Serializer(processor,visual_range=(512,512));base=model.get_base_model()
sites={m.layer_idx:m for m in model.modules() if type(m) is native.Qwen3_5Attention}
if len(sites)!=8 or any(m.config._attn_implementation!='eager' for m in sites.values()):raise ValueError('Eight native eager full-attention sites required')
a.output.mkdir(parents=True,exist_ok=False)
write(a.output/'identity.json',{'config_sha256':sha(args.config),'protocol_sha256':sha(protocol),'export_sha256':a.export_sha256,'source':acceptance['source_sha256'],'training':lineage,'hardware':acceptance['hardware']})
start=time.monotonic();results=[]
for row in rows:
    if time.monotonic()-start>750:raise TimeoutError('Bounded observer time; preserve partials')
    path=W/row['sheet_path']
    if sha(path)!=row['sheet_sha256']:raise ValueError('Sheet changed')
    with Image.open(path) as image:
        image=image.convert('RGB')
        if image.size!=(1024,512):raise ValueError('Sheet size')
        user=render_ego_sensible(row['behaviors'])
        if hashlib.sha256(user.encode()).hexdigest()!=row['sensible_user_text_sha256']:raise ValueError('Prompt changed')
        ser=serializer.ego('ego_sensible',row['id'],user,image,text_only=False)
    if len(ser.image_positions)!=512:raise ValueError('Visual positions')
    inputs={k:v.to('cuda') if hasattr(v,'to') else v for k,v in ser.model_inputs.items()}
    def forward():
        base.model.rope_deltas=None
        with torch.no_grad():out=model(**inputs,use_cache=False,return_dict=True,logits_to_keep=1)
        base.model.rope_deltas=None
        return out.logits.detach().float().cpu()
    reference=forward();captured={};handles=[]
    def hook(layer):
        def observe(module,arguments,output):
            attn=output[1]
            if attn is None or tuple(attn.shape)!=(1,16,len(ser.input_ids),len(ser.input_ids)):raise ValueError('Native probabilities unavailable')
            if layer in captured:raise ValueError('Repeated layer')
            captured[layer]=attn[0,:,-1,ser.image_positions].detach().float().cpu().tolist()
        return observe
    try:
        for layer,module in sites.items():handles.append(module.register_forward_hook(hook(layer)))
        observed=forward()
    finally:
        for handle in handles:handle.remove()
    if not torch.equal(reference,observed):raise ValueError('Observer changed native logits')
    if set(captured)!=set(sites):raise ValueError('Missing layers')
    measured={str(layer):[metrics(head) for head in heads] for layer,heads in captured.items()}
    result={'id':row['id'],'group_id':row['group_id'],'prompt_sha256':ser.prompt_sha256,'num_tokens':len(ser.input_ids),'query_row':'final prompt token','native_logits_exact':True,'layers':measured}
    write(a.output/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'),result);results.append(result)
    print('PROGRESS',a.arm,len(results),len(rows),flush=True)
write(a.output/'summary.json',{'status':'complete','arm':a.arm,'n':len(results),'seconds':time.monotonic()-start,'training':False,'generation':False,'observer_native_parity':'exact for every item'})
(a.output/'COMPLETE').write_text(sha(a.output/'summary.json')+'\n')
