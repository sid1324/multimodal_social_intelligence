import json
from pathlib import Path
import modal
runtime_image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
              'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c'))

ROOT=Path(__file__).resolve().parent
image=runtime_image.add_local_dir(ROOT/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
app=modal.App('srer-native-batch-probe-v1')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
@app.function(image=image,gpu='L40S',cpu=4,memory=49152,timeout=650,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def profile():
 import os,subprocess,time,traceback,hashlib
 root=Path('/data/mixed_batch_probe_v1');root.mkdir(exist_ok=True)
 (root/'batch_probe_launch.lock').mkdir()
 env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
 t=time.monotonic()
 try:
  manifest=json.loads(Path('/payload/manifest.json').read_text())
  for rel,digest in manifest.items():
   if hashlib.sha256((Path('/payload')/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Payload hash mismatch '+rel)
  with (root/'batch_probe.log').open('w') as log:
   result=subprocess.run(['python','-u','/payload/worker.py','--config','/payload/MIXED.json'],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=600)
  receipt={'exit_code':result.returncode,'seconds':time.monotonic()-t,'training_launched':False}
 except Exception:
  receipt={'error':traceback.format_exc(),'seconds':time.monotonic()-t,'training_launched':False}
 (root/'batch_probe_exit.json').write_text(json.dumps(receipt,indent=2));volume.commit()
 return receipt
@app.local_entrypoint()
def main():
 (ROOT/'batch_probe_launch.lock').mkdir()
 result=profile.remote()
 (ROOT/'audit/batch_probe_exit.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
