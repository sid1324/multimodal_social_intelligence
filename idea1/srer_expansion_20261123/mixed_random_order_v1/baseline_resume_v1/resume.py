"""Restore a terminal-verified checkpoint, then execute the unchanged scientific runner."""
from pathlib import Path
import json,hashlib,sys,runpy
P=Path('/payload');OLD=Path('/data/matched_l40s_training_v1/baseline');R=Path('/data/matched_l40s_baseline_resume_v1');OUT=R/'training'
receipt=json.loads((OLD/'training/receipt.json').read_text());assert receipt['status']=='incomplete_time_bound' and 0<receipt['updates']<750
assert json.loads((OLD/'exit.json').read_text())['exit_code']==0
original=json.loads((OLD/'training/identity.json').read_text());assert original['arm']=='baseline' and original['seed']==17
assert hashlib.sha256((P/'train_staged.py').read_bytes()).hexdigest()==original['source_sha256']
sys.path[:0]=[str(P/'multimodal_social_intelligence/grounded_norm_sft/src'),str(P/'final_study_20261120/scripts')]
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch,h1_training
base_init=h1_training.H1Trainer.__init__;calls=0
checkpoint=OLD/'training/checkpoint.pt'
def equal(a,b):
 if torch.is_tensor(a):assert torch.equal(a.cpu(),b.cpu());return
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:equal(a[k],b[k])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):equal(x,y)
 else:assert a==b

def restore(self,*args,**kwargs):
 global calls
 calls+=1;assert calls==1
 base_init(self,*args,**kwargs)
 current=json.loads((OUT/'identity.json').read_text());assert current==original,'Resume identity changed'
 digest=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest()
 before=torch.load(checkpoint,map_location='cpu',weights_only=True);assert before['next_update']==receipt['updates']
 self.load_checkpoint(checkpoint,input_digest=digest)
 proof=R/'restored_state.pt';self.save_checkpoint(proof,input_digest=digest)
 after=torch.load(proof,map_location='cpu',weights_only=True);equal(before,after)
 (R/'RESTORE_VERIFIED.json').write_text(json.dumps({'next_update':self.next_update,'identity':current,'parameters_optimizer_rng_exact':True,'scientific_runner_sha256':original['source_sha256'],'resume_wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
 h1_training.H1Trainer.__init__=base_init
h1_training.H1Trainer.__init__=restore
sys.argv=[str(P/'train_staged.py'),'--seed','17','--arm','baseline','--mode','train','--model-dir','/data/model','--output',str(OUT),'--max-seconds','3300','--admission',str(P/'baseline_admission.json')]
runpy.run_path(str(P/'train_staged.py'),run_name='__main__');assert calls==1
