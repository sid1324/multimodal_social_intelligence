from pathlib import Path
import modal,json
ROOT=Path(__file__).resolve().parent
image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c')
 .add_local_file(ROOT/'aws_profile.tar.gz','/profile.tar.gz'))
app=modal.App('srer-final-eval-profile-v1');volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False,version=2)
@app.function(image=image,gpu='L40S',cpu=2,memory=40960,timeout=1200,retries=0,min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def profile():
 import os,tarfile,subprocess,time,traceback
 r=Path('/data/final_eval_profile_v1');r.mkdir(exist_ok=False)
 local=Path('/home/ubuntu/srer-study/final_eval_v1');local.parent.mkdir(parents=True,exist_ok=True);local.symlink_to(r,target_is_directory=True)
 t=time.monotonic()
 try:
  with tarfile.open('/profile.tar.gz') as tar:tar.extractall(r,filter='data')
  (r/'model').symlink_to('/data/model',target_is_directory=True)
  assert Path('/data/model_COMPLETE.json').exists()
  (r/'SETUP_COMPLETE.json').write_text(json.dumps({'existing_model_receipt':json.loads(Path('/data/model_COMPLETE.json').read_text()),'scope':'bounded timing profile; worker verifies source and adapters'}))
  env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
  for arm in ['baseline','random']:
   with (r/(arm+'.log')).open('w') as log:
    result=subprocess.run(['python','-u',str(r/'evaluation/worker.py'),'--arm',arm,'--profile'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=500)
   (r/(arm+'_exit.json')).write_text(json.dumps({'exit_code':result.returncode}));volume.commit()
   if result.returncode:raise RuntimeError(arm+' profile failed')
  receipt={arm:json.loads((r/'evaluation'/('profile_'+arm)/'COMPLETE.json').read_text()) for arm in ['baseline','random']}
  receipt['elapsed_seconds']=time.monotonic()-t;(r/'COMPLETE.json').write_text(json.dumps(receipt));volume.commit();return receipt
 except BaseException as e:
  (r/'FAILED.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()}));volume.commit();raise
@app.local_entrypoint()
def main():
 (ROOT/'modal_profile.lock').mkdir();result=profile.remote();(ROOT/'modal_profile_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
