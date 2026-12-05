"""Independent matched training jobs reuse verified H100 acceptance, no science changes."""
from pathlib import Path
import json,modal
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(P/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_file(ROOT/'train.py','/payload/train_staged.py')
 .add_local_file(ROOT/'baseline_admission.json','/payload/baseline_admission.json')
 .add_local_file(ROOT/'random_admission.json','/payload/random_admission.json'))
app=modal.App('srer-matched-l40s-training-v1');volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
def run(arm,limit):
 import os,subprocess,time,threading,traceback,hashlib
 from datetime import datetime,timezone
 r=Path('/data/matched_l40s_training_v1')/arm;r.mkdir(parents=True,exist_ok=False)
 start=time.monotonic();stop=threading.Event()
 def persist():
  while not stop.wait(60):
   try:volume.commit()
   except Exception:pass
 threading.Thread(target=persist,daemon=True).start()
 try:
  cutoff=datetime.fromisoformat('2026-11-28T05:59:38.918031+00:00')
  if (cutoff-datetime.now(timezone.utc)).total_seconds()<limit+60:raise RuntimeError('Insufficient deadline room for full bounded training')
  for rel,digest in json.loads(Path('/payload/manifest.json').read_text()).items():
   if hashlib.sha256((Path('/payload')/rel).read_bytes()).hexdigest()!=digest:raise RuntimeError('Payload mismatch '+rel)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4');env.pop('LD_LIBRARY_PATH',None)
  with (r/'training.log').open('w') as log:
   p=subprocess.Popen(['python','-u','/payload/train_staged.py','--seed','17','--arm',arm,'--mode','train','--model-dir','/data/model','--output',str(r/'training'),'--max-seconds',str(limit),'--admission','/payload/'+arm+'_admission.json'],stdout=log,stderr=subprocess.STDOUT,env=env)
   (r/'pid.json').write_text(json.dumps({'pid':p.pid,'arm':arm,'mode':'train','full_updates':750}));volume.commit()
   try:code=p.wait(timeout=limit+60)
   except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=20);raise
  (r/'exit.json').write_text(json.dumps({'exit_code':code,'seconds':time.monotonic()-start,'arm':arm}));volume.commit()
  if code:raise RuntimeError('Training subprocess failed: '+str(code))
  result=json.loads((r/'training/receipt.json').read_text())
  (r/'COMPLETE.json').write_text(json.dumps(result));volume.commit();return result
 except BaseException as e:
  (r/'FAILED.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start}));volume.commit();raise
 finally:stop.set();volume.commit()
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=8520,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def baseline():return run('baseline',8400)
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=22120,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def random():return run('random',22000)
@app.function(image=image,cpu=.125,memory=256,timeout=24000,retries=0,min_containers=0,max_containers=1,scaledown_window=2)
def coordinate():
 from concurrent.futures import ThreadPoolExecutor
 calls={'baseline':baseline.spawn(),'random':random.spawn()}
 def get(pair):
  a,c=pair
  try:return a,c.get()
  except Exception as e:return a,{'error':repr(e)}
 with ThreadPoolExecutor(max_workers=2) as pool:return dict(pool.map(get,calls.items()))
@app.local_entrypoint()
def main():
 (ROOT/'launch.lock').mkdir()
 result=coordinate.remote();(ROOT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
