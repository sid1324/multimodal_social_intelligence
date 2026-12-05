"""Bounded isolated Colab setup; never launches scientific training."""
import subprocess,sys,json,time,os,hashlib,tarfile
from pathlib import Path
R=Path('/content/srer-matched-v1');R.mkdir(exist_ok=True)
(R/'setup.lock').mkdir()
log=(R/'setup.log').open('w',buffering=1)
t=time.monotonic();env=dict(os.environ);env['LD_LIBRARY_PATH']='/usr/lib64-nvidia'
def run(cmd,limit=900):
 print(json.dumps({'command':cmd,'elapsed':time.monotonic()-t}),file=log,flush=True)
 subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=limit)
try:
 run([sys.executable,'-m','pip','install','uv'])
 run([sys.executable,'-m','uv','venv','--python','3.11.6',str(R/'runtime')])
 py=str(R/'runtime/bin/python')
 run([sys.executable,'-m','uv','pip','install','--python',py,'torch==2.14.1','torchvision==0.29.1','--index-url','https://download.pytorch.org/whl/cu130'])
 run([sys.executable,'-m','uv','pip','install','--python',py,'numpy==1.26.4','pillow==13.0.0','peft==0.21.2','accelerate==1.15.0','safetensors==0.8.0','git+https://github.com/huggingface/transformers.git@f348d3dcfa9317bed603e01b8ca22b11fe59615c'])
 deadline=time.monotonic()+900
 while not (R/'payload.tar.gz').exists():
  if time.monotonic()>deadline:raise TimeoutError('Study upload did not finish')
  time.sleep(5)
 with tarfile.open(R/'payload.tar.gz','r:gz') as tar:tar.extractall(R,filter='data')
 manifest=json.loads((R/'payload/manifest.json').read_text())
 for rel,expected in manifest.items():
  assert hashlib.sha256((R/'payload'/rel).read_bytes()).hexdigest()==expected,rel
 run([py,'-c',"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-9B',revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',local_dir='/content/srer-matched-v1/model',allow_patterns=['*.json','*.safetensors'])"],1200)
 (R/'SETUP_COMPLETE.json').write_text(json.dumps({'seconds':time.monotonic()-t,'files_verified':len(manifest),'scientific_training_started':False}))
except BaseException as e:
 (R/'SETUP_FAILED.json').write_text(json.dumps({'error':repr(e),'seconds':time.monotonic()-t}));raise
