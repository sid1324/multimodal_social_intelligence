import json,hashlib,torch,os,shutil
from pathlib import Path
from safetensors.torch import load_file,save_file
R=Path(__file__).resolve().parent.parent;F=R/'mixed_full_b_v1';P=F/'payload';D=P/'adapters/MIXED';D.mkdir(parents=True,exist_ok=True);source=R/'scoring_audit_v1/mixed_source';old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source/'checkpoint.pt')=='2ae0342b5e5b7826a061e8510c45c178f870b73e16ffbcf4c4c6592ad56ec83f'
run=json.loads((source/'run.json').read_text());c=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=True)
contract={k:run[k] for k in ('data','code','hardware','profile_sha256','seed','arm')};assert c['input_digest']==hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest();assert c['next_update']==750 and run['status']=='complete' and run['arm']=='mixture' and run['seed']==17
state={k.replace('.default.weight','.weight'):v.contiguous() for k,v in c['parameters'].items()};template=load_file(str(old/'adapters/B1/adapter_model.safetensors'))
assert set(state)==set(template) and len(state)==304
for k,v in state.items():assert v.shape==template[k].shape and v.dtype==torch.float32 and torch.isfinite(v).all()
save_file(state,str(D/'adapter_model.safetensors'))
reloaded=load_file(str(D/'adapter_model.safetensors'));assert all(torch.equal(v,reloaded[k]) for k,v in state.items())
shutil.copyfile(old/'adapters/B1/adapter_config.json',D/'adapter_config.json')
report={'passed':True,'checks':['source checksum','training contract','750 final updates','all304 tensor names/shapes/FP32/finite','exact safetensors roundtrip'],'identity':{'arm':'MIXED','seed':17,'updates':750,'original_arm':'mixture','source_checkpoint_sha256':sha(source/'checkpoint.pt'),'run_sha256':sha(source/'run.json'),'training_hardware':run['hardware'],'comparison_limitation':'different training corpus/budget and training hardware; stronger baseline comparison, not controlled regularizer ablation'}}
(D/'export_report.json').write_text(json.dumps(report,indent=2)+'\n')
f=json.loads((R/'screen_b_full_v1/freeze.json').read_text());ids=f['full_ids'];rows={d['id']:d for d in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())};(P/'inputs.jsonl').write_text(''.join(json.dumps(rows[i])+'\n' for i in ids))
for i in ids:
 src=old/'media'/rows[i]['sheet_path'];dst=P/'media'/rows[i]['sheet_path'];dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():os.link(src,dst)
shutil.copyfile(R/'screen_b_full_v1/payload/worker.py',P/'worker.py');(P/'bridge_references.json').write_text('{}\n')
f.update(arms=['MIXED'],scope='post-screen stronger mixed-SFT baseline comparison, not confirmation');(F/'freeze.json').write_text(json.dumps(f,indent=2)+'\n')
prot=json.loads((R/'screen_b_full_v1/payload/protocol.json').read_text());prot.update(ids=ids,arms=['MIXED'],stage='mixed_full_b_v1',freeze_sha256=sha(F/'freeze.json'));(P/'protocol.json').write_text(json.dumps(prot,indent=2)+'\n')
cfg=json.loads((R/'payload/B1.json').read_text());cfg.update(arm='MIXED',adapter_dir='/payload/adapters/MIXED',export_sha256=sha(D/'export_report.json'),output='/data/srer_mixed_full_b_v1/outputs/MIXED');(P/'MIXED.json').write_text(json.dumps(cfg,indent=2)+'\n')
m={}
for src in (old/'accepted_port').rglob('*'):
 if src.is_file() and '__pycache__' not in src.parts and not src.name.startswith('.'):m[str(src.relative_to(old))]=sha(src)
for src in P.rglob('*'):
 if src.is_file() and src.name!='manifest.json':m[str(src.relative_to(P))]=sha(src)
(P/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
s=(R/'targeted_full_b_v1/run.py').read_text().replace('srer-targeted-full-b-v1','srer-mixed-full-b-v1').replace('srer_targeted_full_b_v1','srer_mixed_full_b_v1').replace("check.remote('H-T')","check.remote('MIXED')")
s=s.replace(" .add_local_dir(OLD/'adapters','/payload/adapters',ignore=['**/.DS_Store','**/._*','**/__pycache__/**'])\n",'')
(F/'run.py').write_text(s)
(F/'budget_admission.json').write_text(json.dumps({'admitted':True,'overall_reserved_after':105.5,'modal_reserved_after':45.5,'reserved_this_run':2.8,'overall_cap':110,'modal_cap':50,'hard_gpu_seconds':3600},indent=2))
print(report)
