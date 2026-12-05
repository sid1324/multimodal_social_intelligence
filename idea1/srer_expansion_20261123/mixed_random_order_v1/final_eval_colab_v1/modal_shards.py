from pathlib import Path
import modal,json
ROOT=Path(__file__).resolve().parent
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_file(ROOT/'aws_profile.tar.gz','/profile.tar.gz')
 .add_local_file(ROOT/'shard_worker.py','/shard_worker.py')
 .add_local_file(ROOT/'parallel_shards_admission.json','/admission.json')
 .add_local_file(ROOT/'cross_provider_parity.json','/parity.json'))
app=modal.App('srer-final-matched-parallel-v1');volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=16500,retries=0,min_containers=0,max_containers=2,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def evaluate(shard):
 import os,tarfile,subprocess,time,traceback,shutil,threading,hashlib
 assert shard in [1,2];assert json.loads(Path('/parity.json').read_text())['passed']
 r=Path('/data/final_matched_shard'+str(shard)+'_v1');r.mkdir(exist_ok=False);t=time.monotonic();stop=threading.Event()
 def persist():
  while not stop.wait(60):
   try:volume.commit()
   except Exception:pass
 threading.Thread(target=persist,daemon=True).start()
 try:
  with tarfile.open('/profile.tar.gz') as tar:tar.extractall(r,filter='data')
  with tarfile.open('/data/final_eval_all_media.tar') as tar:tar.extractall(r,filter='data')
  (r/'model').symlink_to('/data/model',target_is_directory=True)
  shutil.copy('/shard_worker.py',r/'evaluation/shard_worker.py');shutil.copy('/admission.json',r/'admission.json')
  pins=json.loads((r/'payload/configs/runtime_pins.json').read_text())
  for name,expected in {**pins['model']['safetensors_shard_sha256'],'config.json':pins['model']['config_sha256']}.items():
   h=hashlib.sha256()
   with (r/'model'/name).open('rb') as f:
    for b in iter(lambda:f.read(8388608),b''):h.update(b)
   assert h.hexdigest()==expected,name
  (r/'SETUP_COMPLETE.json').write_text(json.dumps({'model_hash_verified':True}))
  env=dict(os.environ,SRER_RUN_ROOT=str(r));env.pop('LD_LIBRARY_PATH',None)
  for arm in ['baseline','random']:
   with (r/(arm+'.log')).open('w') as log:
    q=subprocess.run(['python','-u',str(r/'evaluation/shard_worker.py'),'--arm',arm,'--shard',str(shard)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,16350-(time.monotonic()-t)))
   (r/(arm+'_exit.json')).write_text(json.dumps({'exit_code':q.returncode}));volume.commit()
   if q.returncode:raise RuntimeError(arm+' failed')
  receipt={'shard':shard,'items_per_arm':215,'elapsed':time.monotonic()-t};(r/'COMPLETE.json').write_text(json.dumps(receipt));volume.commit();return receipt
 except BaseException as e:
  (r/'FAILED.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()}));volume.commit();raise
 finally:stop.set();volume.commit()
@app.function(image=image,cpu=.125,memory=256,timeout=17200,retries=0,min_containers=0,max_containers=1,scaledown_window=2)
def coordinate():
 calls=[evaluate.spawn(i) for i in [1,2]]
 return [call.get() for call in calls]
@app.local_entrypoint()
def main():
 (ROOT/'modal_shards.lock').mkdir();result=coordinate.remote();(ROOT/'modal_shards_result.json').write_text(json.dumps(result));print(result)
