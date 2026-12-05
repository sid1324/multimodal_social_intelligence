"""One bounded matched pair. Original scientific operations; staged budget admission."""
import json
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_dir(P/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])
 .add_local_file(ROOT/'train.py','/payload/train_staged.py')
 .add_local_file(P/'colab_v1/input_scan_reference.json','/payload/input_scan_reference.json'))
app=modal.App('srer-matched-pair-h100-v1')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
@app.function(image=image,gpu='H100:2',cpu=8,memory=98304,timeout=10400,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def run_pair():
 import subprocess,os,time,hashlib,traceback,threading
 from datetime import datetime,timezone
 r=Path('/data/matched_pair_h100_v1');r.mkdir(exist_ok=False)
 start=time.monotonic();stop=threading.Event()
 def save(name,x):
  t=r/(name+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,r/name);volume.commit()
 def persist():
  while not stop.wait(60):
   try:volume.commit()
   except Exception:pass
 threading.Thread(target=persist,daemon=True).start()
 def launch(mode,limits):
  jobs=[]
  for idx,arm in enumerate(['baseline','random']):
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idx),OMP_NUM_THREADS='4');env.pop('LD_LIBRARY_PATH',None)
   out=r/(mode+'_'+arm);log=open(r/(mode+'_'+arm+'.log'),'w')
   cmd=['python','-u','/payload/train_staged.py','--seed','17','--arm',arm,'--mode',mode,'--model-dir','/data/model','--output',str(out),'--max-seconds',str(limits[arm])]
   if mode=='train':cmd+=['--admission',str(r/(arm+'_admission.json'))]
   q=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env);jobs.append((arm,q,log))
  save(mode+'_pids.json',{a:p.pid for a,p,l in jobs})
  end=time.monotonic()+max(limits.values())+90
  while any(p.poll() is None for a,p,l in jobs):
   if time.monotonic()>end:
    for a,p,l in jobs:
     if p.poll() is None:p.terminate()
    raise TimeoutError(mode+' exceeded bound')
   time.sleep(5)
  for a,p,l in jobs:l.close()
  exits={a:p.returncode for a,p,l in jobs};save(mode+'_exit.json',exits)
  if any(exits.values()):raise RuntimeError(mode+' failed: '+str(exits))
 try:
  for rel,digest in json.loads(Path('/payload/manifest.json').read_text()).items():
   if hashlib.sha256((Path('/payload')/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Payload hash mismatch '+rel)
  launch('accept',{'baseline':700,'random':700})
  identities={a:json.loads((r/('accept_'+a)/'identity.json').read_text()) for a in ['baseline','random']}
  initial=[json.loads((r/('accept_'+a)/'initial_adapter.json').read_text()) for a in identities]
  assert initial[0]==initial[1],'Initial adapters differ'
  assert identities['baseline']['hardware']==identities['random']['hardware'],'Hardware/runtime mismatch'
  assert identities['baseline']['data']==identities['random']['data'],'Input contracts differ'
  cutoff=datetime.fromisoformat('2026-11-28T03:24:21+00:00')
  remaining=min(10200-(time.monotonic()-start),(cutoff-datetime.now(timezone.utc)).total_seconds()-120)
  projected={};limits={}
  for arm,identity in identities.items():
   out=r/('accept_'+arm);receipt=json.loads((out/'receipt.json').read_text())
   assert receipt['status']=='accumulated_update_resume_checks_passed'
   assert receipt['eta_zero_gradient_parity_passed'] and receipt['model_weights_hash_verified']
   by={}
   for f in out.glob('update_*.json'):
    z=json.loads(f.read_text());by.setdefault(z['source'],[]).append(z['seconds'])
   assert set(by)=={'normbank','normlens','videonorms'}
   projected[arm]=1.25*sum(n*max(by[k]) for k,n in {'normbank':264,'normlens':264,'videonorms':222}.items())+150
   if projected[arm]>remaining:raise RuntimeError('Full750 update projection exceeds bounded remaining time: '+arm+' '+str(projected[arm]))
   limits[arm]=int(remaining)-30
   save(arm+'_admission.json',{'scientific_training_admitted':True,'hardware':identity['hardware'],'source_sha256':identity['source_sha256'],'seeds':[17],'eta_zero_gradient_parity_passed':True,'full_batch_resume_passed':True,'model_weights_hash_verified':True,'training_budget_reserved':True,'full_evaluation_budget_reserved':False,'compute_cutoff_utc':cutoff.isoformat(),'scope':'User-authorized staged training; evaluation remains pending, no efficacy claims'})
  save('TRAINING_ADMITTED.json',{'projected_seconds_with_margin':projected,'limits':limits,'paired_initialization_verified':True,'evaluation_pending':True})
  launch('train',limits)
  save('COMPLETE.json',{'seconds':time.monotonic()-start,'receipts':{a:json.loads((r/('train_'+a)/'receipt.json').read_text()) for a in identities}})
 except BaseException as e:
  save('FAILED.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
 finally:
  stop.set();volume.commit()
 return {'root':str(r),'seconds':time.monotonic()-start}
@app.local_entrypoint()
def main():
 (ROOT/'launch.lock').mkdir()
 try:result=run_pair.remote()
 except BaseException as e:
  (ROOT/'local_failure.json').write_text(json.dumps({'error':repr(e)}));raise
 (ROOT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
