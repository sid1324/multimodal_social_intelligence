import json
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'completion_control_v1/payload'
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
 'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(OLD/'accepted_port','/payload/accepted_port',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_dir(OLD/'adapters','/payload/adapters',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_dir(ROOT/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**']))
app=modal.App('srer-rapid-screen-preflight-v1')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False)
@app.function(image=image,gpu='L40S',cpu=4,memory=49152,timeout=1200,retries=0,max_containers=2,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def check(arm):
 import subprocess,os,time,traceback
 start=time.monotonic(); root=Path('/data/rapid_screen_v1');root.mkdir(exist_ok=True)
 (root/(arm+'.lock')).mkdir()
 env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
 try:
  with (root/(arm+'.log')).open('w') as log:
   p=subprocess.run(['python','-u','/payload/worker.py','--config','/payload/'+arm+'.json'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1100)
  success=p.returncode==0 and (root/'preflight'/arm/'COMPLETE').exists()
  receipt={'arm':arm,'status':'complete' if success else 'failed','exit_code':p.returncode,'seconds':time.monotonic()-start}
 except Exception:
  receipt={'arm':arm,'status':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-start}
 (root/(arm+'_receipt.json')).write_text(json.dumps(receipt,indent=2));volume.commit();return receipt
@app.local_entrypoint()
def main():
 (ROOT/'launch.lock').mkdir()
 baseline=check.remote('B1')
 (ROOT/'B1_receipt.json').write_text(json.dumps(baseline,indent=2))
 if baseline['status']!='complete':raise RuntimeError('B1 preflight failed; no other GPU calls launched')
 results=[baseline]+list(check.map(['H-T','H-R']))
 (ROOT/'preflight_receipt.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
