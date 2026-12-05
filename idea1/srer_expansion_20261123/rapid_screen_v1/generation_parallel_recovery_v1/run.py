import json
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent.parent/'completion_control_v1/payload'
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
 'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(OLD/'accepted_port','/payload/accepted_port',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_dir(OLD/'adapters','/payload/adapters',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_dir(ROOT/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**']))
app=modal.App('srer-generation-parallel-recovery-v1')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False)
@app.function(image=image,gpu='L40S',cpu=4,memory=49152,timeout=1300,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def check(arm):
 import subprocess,os,time,traceback
 start=time.monotonic(); root=Path('/data/srer_generation_parallel_recovery_v1');root.mkdir(exist_ok=True)
 (root/(arm+'.lock')).mkdir()
 env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
 try:
  with (root/(arm+'.log')).open('w') as log:
   p=subprocess.run(['python','-u','/payload/worker.py','--config','/payload/'+arm+'.json'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
  success=p.returncode==0 and (root/'outputs'/arm/'COMPLETE').exists()
  receipt={'arm':arm,'status':'complete' if success else 'failed','exit_code':p.returncode,'seconds':time.monotonic()-start}
 except Exception:
  receipt={'arm':arm,'status':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-start}
 (root/(arm+'_receipt.json')).write_text(json.dumps(receipt,indent=2));volume.commit();return receipt
@app.function(image=image,cpu=2,memory=8192,timeout=1500,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def pipeline():
 root=Path('/data/srer_generation_parallel_recovery_v1');root.mkdir(exist_ok=True);(root/'pipeline.lock').mkdir()
 results=list(check.map([str(i) for i in range(1)]))
 volume.reload()
 (root/'pipeline_receipt.json').write_text(json.dumps(results,indent=2))
 volume.commit()
 return results
@app.local_entrypoint()
def main():
 budget=json.loads((ROOT/'budget_admission.json').read_text())
 if not budget.get('admitted') or budget['overall_reserved_after']>budget['overall_cap'] or budget['modal_reserved_after']>budget['modal_cap']:raise RuntimeError('Budget not admitted')
 (ROOT/'launch.lock').mkdir()
 results=pipeline.remote()
 (ROOT/'pipeline_receipt.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
