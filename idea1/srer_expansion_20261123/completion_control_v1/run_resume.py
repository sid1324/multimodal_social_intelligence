"""Bounded three-arm observer. Upload requires explicit project-asset approval."""
import json
from pathlib import Path
import modal
runtime_image=(modal.Image.debian_slim(python_version='3.11').apt_install('git')
 .pip_install('torch==2.14.1','torchvision==0.29.1',index_url='https://download.pytorch.org/whl/cu130')
 .pip_install('numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0',
              'git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c'))
ROOT=Path(__file__).resolve().parent
image=runtime_image.add_local_dir(ROOT/'payload','/payload',ignore=['**/.DS_Store','**/._*','**/__pycache__/**']).add_local_dir(ROOT/'recovery','/recovery',ignore=['**/.DS_Store','**/__pycache__/**'])
app=modal.App('srer-completion-control-resume1')
volume=modal.Volume.from_name('srer-attention32-20261126',create_if_missing=False)
def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n')
@app.function(image=image,gpu='L40S',cpu=4,memory=49152,timeout=7200,retries=0,max_containers=1,min_containers=0,buffer_containers=0,scaledown_window=2,volumes={'/data':volume})
def resume():
 import subprocess,os,time,threading,traceback,sys
 sys.path.insert(0,'/recovery')
 from resume_storage import verify_snapshot
 root=Path('/data/completion_control_resume1');root.mkdir(exist_ok=False)
 started=time.monotonic()
 try:
  m=json.loads(Path('/recovery/resume_manifest.json').read_text())
  for arm in ('B1','H-T','H-R'):
   cfg=json.loads(Path('/payload/'+arm+'.json').read_text());verify_snapshot(cfg['output'],m['arms'][arm])
   if m['arms'][arm]['n_remaining']==0:continue
   remaining=7000-(time.monotonic()-started)
   if remaining<120:raise TimeoutError('Remaining recovery bound exhausted')
   env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
   with (root/(arm+'.log')).open('w') as log:
    proc=subprocess.Popen(['python','-u','/recovery/worker.py','--config','/payload/'+arm+'.json'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    timer=threading.Timer(remaining,proc.kill);timer.start()
    try:
     for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
     code=proc.wait()
    finally:timer.cancel()
   save(root/(arm+'_exit.json'),{'exit_code':code});volume.commit()
   if code or not Path(cfg['output'],'COMPLETE').exists():raise RuntimeError(arm+' incomplete; preserve and stop')
  result={'status':'complete','seconds':time.monotonic()-started}
 except Exception:result={'status':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-started}
 save(root/'run_receipt.json',result);volume.commit();return json.dumps(result)
@app.local_entrypoint()
def main():
 import subprocess,sys
 sys.path.insert(0,str(ROOT))
 from build_resume_manifest import terminal_receipt
 mpath=ROOT/'recovery/resume_manifest.json'
 if not mpath.exists():raise ValueError('No terminal-verified resume manifest; launch forbidden')
 apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json'],text=True));terminal_receipt(apps)
 (ROOT/'resume_launch.lock').mkdir()
 result=json.loads(resume.remote());save(ROOT/'resume_receipt.json',result);print(json.dumps(result))
