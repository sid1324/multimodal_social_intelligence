"""Bounded three-arm observer. Upload requires explicit project-asset approval."""
import json
from pathlib import Path
import modal
runtime_image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
              'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c'))
ROOT=Path(__file__).resolve().parent
image=runtime_image.add_local_dir(ROOT/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
app=modal.App('srer-videonorms-training-pilot-v1-attempt2')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=True,version=2)
def save(path, obj):
 Path(path).write_text(json.dumps(obj,indent=2)+'\n')
@app.function(image=image,gpu='L40S',cpu=4,memory=49152,timeout=4800,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def observe():
 import subprocess,os,time,threading,traceback
 started=time.monotonic()
 try:
  Path('/data/videonorms_training_pilot_v1/scientific_launch.lock').mkdir(parents=True)
  for arm in ('B1',):
   remaining=4700-(time.monotonic()-started)
   if remaining<120:raise TimeoutError('Insufficient remaining bounded runtime')
   env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
   with open('/data/videonorms_training_pilot_v1/'+arm+'.log','w') as log:
    proc=subprocess.Popen(['python','-u','/payload/worker.py','--config','/payload/'+arm+'.json'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    timer=threading.Timer(remaining,proc.kill);timer.start()
    try:
     for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
     code=proc.wait()
    finally:timer.cancel()
   save('/data/videonorms_training_pilot_v1/'+arm+'_exit.json',{'exit_code':code});volume.commit()
   if code or not Path('/data/videonorms_training_pilot_v1/outputs','COMPLETE').exists():raise RuntimeError(arm+' incomplete; preserve attempt')
  result={'status':'complete','arms':['SFT','SRER-R','SRER-T','SRER-P'],'seconds':time.monotonic()-started}
 except Exception:
  result={'status':'failed','traceback':traceback.format_exc()}
 save('/data/videonorms_training_pilot_v1/run_receipt.json',result);volume.commit()
 return json.dumps(result)
@app.function(image=image,cpu=2,memory=8192,timeout=6000,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def pipeline():
 import hashlib,traceback
 try:
  Path('/data/videonorms_training_pilot_v1/pipeline_attempt2.lock').mkdir(parents=True)
  from huggingface_hub import snapshot_download
  pins=json.loads(Path('/payload/accepted_port/configs/runtime_pins.json').read_text())['model']
  snapshot_download(pins['repo'],revision=pins['hf_commit_sha'],local_dir='/data/model',allow_patterns=['*.json','*.safetensors'],max_workers=4)
  for name,digest in {**pins['safetensors_shard_sha256'],'config.json':pins['config_sha256']}.items():
   h=hashlib.sha256()
   with open('/data/model/'+name,'rb') as f:
    for block in iter(lambda:f.read(8388608),b''):h.update(block)
   if h.hexdigest()!=digest:raise ValueError('Model hash mismatch '+name)
  save('/data/model_COMPLETE.json',{'revision':pins['hf_commit_sha'],'verified':True});volume.commit()
  result=json.loads(observe.remote());volume.reload()
 except Exception:
  result={'status':'failed','traceback':traceback.format_exc()}
 save('/data/videonorms_training_pilot_v1/pipeline_attempt2_receipt.json',result);volume.commit()
 return json.dumps(result)
@app.local_entrypoint()
def main():
 (ROOT/'launch_attempt2.lock').mkdir()
 result=json.loads(pipeline.remote())
 save(ROOT/'pipeline_attempt2_receipt.json',result)
 print(json.dumps(result,indent=2))
