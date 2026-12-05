"""Fresh matched L40S pair, native acceptance then automatic bounded training."""
from pathlib import Path
import json,modal
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(P/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_file(ROOT/'train.py','/payload/train_staged.py')
 .add_local_file(ROOT/'window.json','/payload/l40s_window.json')
 .add_local_file(P/'colab_v1/input_scan_reference.json','/payload/input_scan_reference.json'))
app=modal.App('srer-matched-l40s-v1');volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
def run(arm,hardlimit):
 import os,subprocess,time,threading,traceback,hashlib,math
 from datetime import datetime,timezone
 root=Path('/data/matched_l40s_v1');r=root/arm;r.mkdir(parents=True,exist_ok=False)
 start=time.monotonic();stop=threading.Event();env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4');env.pop('LD_LIBRARY_PATH',None)
 def save(name,x):
  t=r/(name+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,r/name);volume.commit()
 def launch(mode,limit):
  with (r/(mode+'.log')).open('w') as log:
   cmd=['python','-u','/payload/train_staged.py','--seed','17','--arm',arm,'--mode',mode,'--model-dir','/data/model','--output',str(r/mode),'--max-seconds',str(limit)]
   if mode=='train':cmd+=['--admission',str(r/'admission.json')]
   p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env);save(mode+'_pid.json',{'pid':p.pid,'arm':arm,'mode':mode})
   try:code=p.wait(timeout=limit+45)
   except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=20);raise
  save(mode+'_exit.json',{'exit_code':code,'seconds':time.monotonic()-start})
  if code:raise RuntimeError(mode+' failed '+str(code))
 def persist():
  while not stop.wait(60):
   try:volume.commit()
   except Exception:pass
 try:
  cutoff=datetime.fromisoformat(json.loads(Path('/payload/l40s_window.json').read_text())['cutoff_utc'])
  for rel,digest in json.loads(Path('/payload/manifest.json').read_text()).items():
   if hashlib.sha256((Path('/payload')/rel).read_bytes()).hexdigest()!=digest:raise RuntimeError('Payload mismatch '+rel)
  launch('accept',700)
  z=json.loads((r/'accept/receipt.json').read_text());assert z['status']=='accumulated_update_resume_checks_passed' and z['eta_zero_gradient_parity_passed'] and z['model_weights_hash_verified']
  by={}
  for f in (r/'accept').glob('update_*.json'):
   q=json.loads(f.read_text());by.setdefault(q['source'],[]).append(q['seconds'])
  assert len(list((r/'accept').glob('update_*.json')))==6
  project=150+1.25*sum(n*max(by[k]) for k,n in {'normbank':264,'normlens':264,'videonorms':222}.items())
  available=min(hardlimit-(time.monotonic()-start)-240,(cutoff-datetime.now(timezone.utc)).total_seconds()-240)
  if project>available:raise RuntimeError('750 update estimate cannot fit bounded runtime '+str(project))
  save('READY.json',{'identity':z['identity'],'initial':json.loads((r/'accept/initial_adapter.json').read_text()),'projected_seconds':project})
  peer=root/('random' if arm=='baseline' else 'baseline');deadline=time.monotonic()+900
  while not (peer/'READY.json').exists():
   if (peer/'FAILED.json').exists():raise RuntimeError('Peer acceptance failed; do not train unmatched arm')
   if time.monotonic()>deadline:raise TimeoutError('Peer acceptance not ready')
   time.sleep(10);volume.reload()
  own=json.loads((r/'READY.json').read_text());other=json.loads((peer/'READY.json').read_text())
  assert own['initial']==other['initial'],'Paired initialization mismatch'
  for key in ['hardware','data','source_sha256']:assert own['identity'][key]==other['identity'][key],key+' mismatch'
  available=int(min(hardlimit-(time.monotonic()-start)-150,(cutoff-datetime.now(timezone.utc)).total_seconds()-150))
  if project>available:raise RuntimeError('Peer wait exhausted admitted training time')
  admission={'scientific_training_admitted':True,'hardware':own['identity']['hardware'],'source_sha256':own['identity']['source_sha256'],'seeds':[17],'initial_adapter_sha256':own['initial']['sha256'],'eta_zero_gradient_parity_passed':True,'full_batch_resume_passed':True,'model_weights_hash_verified':True,'training_budget_reserved':True,'full_evaluation_budget_reserved':False,'compute_cutoff_utc':cutoff.isoformat(),'scope':'Fresh matched L40S pair; frozen scientific protocol; evaluation pending'}
  save('admission.json',admission);save('TRAINING_ADMITTED.json',{'max_seconds':available,'projection':project,'paired_checks_passed':True})
  threading.Thread(target=persist,daemon=True).start();launch('train',available)
  result=json.loads((r/'train/receipt.json').read_text());save('COMPLETE.json',result);return result
 except BaseException as e:
  save('FAILED.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
 finally:stop.set();volume.commit()
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=12000,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def baseline():return run('baseline',12000)
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=21000,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def random():return run('random',21000)
@app.function(image=image,cpu=.125,memory=256,timeout=24000,retries=0,min_containers=0,max_containers=1,scaledown_window=2)
def coordinate():
 # Server-side parent keeps both calls alive independently of the local client.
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
