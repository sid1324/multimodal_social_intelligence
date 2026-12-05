"""Isolated pinned scientific dependency build and bounded GPU sanity check."""
import json
from pathlib import Path
import modal
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
              'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c'))
app=modal.App('srer-attention-runtime-v2')
def _probe():
 import torch,hashlib,inspect,platform,subprocess,importlib.metadata
 from transformers.models.qwen3_5 import modeling_qwen3_5 as native
 source=Path(inspect.getfile(native));digest=hashlib.sha256(source.read_bytes()).hexdigest()
 assert digest=='63b50baa3ad02a94ea04ebf5e24a9a2da09cc879f165123a82943dff1a2dc825','Native source differs'
 torch.manual_seed(17)
 x=torch.randn((128,128),device='cuda',dtype=torch.bfloat16,requires_grad=True);y=(x@x.T).float().square().mean();y.backward()
 assert torch.isfinite(y) and torch.isfinite(x.grad).all()
 return {'status':'dependency_source_and_bf16_smoke_only_NOT_model_acceptance','python':platform.python_version(),
         'modeling_sha256':digest,'torch':torch.__version__,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True),
         'packages':sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),'still_required':['full model and all3 adapter identity','original processor fixtures','per-item exact native observer parity']}
@app.function(image=image,gpu='L40S',cpu=2,memory=4096,timeout=180,retries=0,max_containers=1)
def probe():
 import traceback,json
 try:return json.dumps({'ok':True,'result':_probe()})
 except Exception as exc:return json.dumps({'ok':False,'error_type':type(exc).__name__,'traceback':traceback.format_exc()})
@app.local_entrypoint()
def main():
 out=Path(__file__).with_name('runtime_attempt2_receipt.json')
 if out.exists():raise RuntimeError('Existing receipt; inspect before retry')
 r=json.loads(probe.remote());out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='packages'},indent=2))
