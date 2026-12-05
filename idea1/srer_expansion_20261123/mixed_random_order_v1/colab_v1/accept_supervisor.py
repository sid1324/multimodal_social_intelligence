"""Single bounded technical acceptance owner; cannot admit scientific training."""
from pathlib import Path
import os,subprocess,time,json,hashlib,shutil,traceback
R=Path('/content/srer-matched-v1');(R/'acceptance_owner.lock').mkdir()
start=time.monotonic();env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None);env['OMP_NUM_THREADS']='4'
def save(name,obj):(R/name).write_text(json.dumps(obj,indent=2))
try:
 deadline=time.monotonic()+1500
 while not (R/'SETUP_COMPLETE.json').exists():
  if (R/'SETUP_FAILED.json').exists():raise RuntimeError('Setup failed')
  if time.monotonic()>deadline:raise TimeoutError('Setup wait exceeded')
  time.sleep(10)
 p=R/'payload'
 for name in ['train_matched_colab_v1.py','input_scan_reference.json']:
  assert not (p/name).exists();shutil.copyfile(Path('/content')/name,p/name)
 save('acceptance_source.json',{'sha256':hashlib.sha256((p/'train_matched_colab_v1.py').read_bytes()).hexdigest(),'scientific_training_started':False})
 receipts=[]
 for arm in ['baseline','random']:
  out=R/('accept_'+arm)
  with (R/('accept_'+arm+'.log')).open('w') as log:
   q=subprocess.run([str(R/'runtime/bin/python'),'-u',str(p/'train_matched_colab_v1.py'),'--seed','17','--arm',arm,'--mode','accept','--model-dir',str(R/'model'),'--output',str(out),'--max-seconds','1800'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
  receipts.append({'arm':arm,'exit':q.returncode,'receipt_present':(out/'receipt.json').exists()});save('acceptance_progress.json',receipts)
  if q.returncode!=0 or not (out/'receipt.json').exists():raise RuntimeError('Acceptance failed: '+arm)
 a=json.loads((R/'accept_baseline/initial_adapter.json').read_text());b=json.loads((R/'accept_random/initial_adapter.json').read_text())
 assert a==b,'Paired initialization mismatch'
 save('ACCEPTANCE_COMPLETE.json',{'receipts':receipts,'initial_adapter_pair_equal':True,'seconds':time.monotonic()-start,'scientific_training_admitted':False,'remaining':['evaluation throughput','full-workload credit admission','evaluation integration']})
except BaseException as e:
 save('ACCEPTANCE_FAILED.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start,'scientific_training_started':False});raise
