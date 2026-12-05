from pathlib import Path
import json,modal
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;M=P/'pair_l40s_train_v1'
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(P/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_file(M/'train.py','/payload/train_staged.py')
 .add_local_file(M/'baseline_admission.json','/payload/baseline_admission.json')
 .add_local_file(M/'random_admission.json','/payload/random_admission.json'))

image=image.add_local_file(ROOT/'resume.py','/payload/resume.py')
app=modal.App('srer-baseline-exact-resume-v1');volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=3450,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def resume():
 import os,subprocess,threading,time,traceback
 r=Path('/data/matched_l40s_baseline_resume_v1');(r/'gpu_owner.lock').mkdir();stop=threading.Event()
 def persist():
  while not stop.wait(60):
   try:volume.commit()
   except Exception:pass
 threading.Thread(target=persist,daemon=True).start()
 try:
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4');env.pop('LD_LIBRARY_PATH',None)
  with (r/'resume.log').open('w') as log:q=subprocess.run(['python','-u','/payload/resume.py'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3400)
  (r/'exit.json').write_text(json.dumps({'exit_code':q.returncode}));volume.commit()
  if q.returncode:raise RuntimeError('Resume failed '+str(q.returncode))
  result=json.loads((r/'training/receipt.json').read_text());(r/'COMPLETE.json').write_text(json.dumps(result));volume.commit();return result
 except BaseException as e:
  (r/'FAILED.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()}));volume.commit();raise
 finally:stop.set();volume.commit()
@app.function(image=image,cpu=.125,memory=256,timeout=10000,retries=0,min_containers=0,max_containers=1,scaledown_window=2,volumes={'/data':volume})
def wait_then_resume():
 import time
 old=Path('/data/matched_l40s_training_v1/baseline');r=Path('/data/matched_l40s_baseline_resume_v1');r.mkdir(exist_ok=False);volume.commit();deadline=time.monotonic()+5400
 while time.monotonic()<deadline:
  volume.reload()
  if (old/'FAILED.json').exists():raise RuntimeError('Unexpected predecessor failure: no automatic retry')
  if (old/'COMPLETE.json').exists() and (old/'exit.json').exists():
   receipt=json.loads((old/'COMPLETE.json').read_text());assert json.loads((old/'exit.json').read_text())['exit_code']==0
   if receipt['status']=='complete' and receipt['updates']==750:
    (r/'NO_RESUME_NEEDED.json').write_text(json.dumps(receipt));volume.commit();return receipt
   assert receipt['status']=='incomplete_time_bound' and 0<receipt['updates']<750
   return resume.remote()
  time.sleep(30)
 raise TimeoutError('Predecessor not terminal; no GPU launched')
@app.local_entrypoint()
def main():
 (ROOT/'launch.lock').mkdir();result=wait_then_resume.remote();(ROOT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
