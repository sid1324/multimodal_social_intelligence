import json,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parent.parent;F=R/'generation_full_b_v1';P=F/'payload';P.mkdir(parents=True,exist_ok=True);old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
f=json.loads((R/'screen_b_full_v1/freeze.json').read_text());ids=f['full_ids'];src={d['id']:d for d in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())}
(P/'inputs.jsonl').write_text(''.join(json.dumps(src[i])+'\n' for i in ids))
for i in ids:
 p=old/'media'/src[i]['sheet_path'];q=P/'media'/src[i]['sheet_path'];q.parent.mkdir(parents=True,exist_ok=True)
 if not q.exists():os.link(p,q)
f.update(arms=['B1'],scope='matched518 native1024-token free-generation diagnostic; original prompts without option-scoring suffix',generation={'max_new_tokens':1024,'do_sample':False,'use_cache':True,'stopping':'unchanged native generation_config','parser':'original strict final-line single integer','justification':'conditioned on generated action; invalid action counts as incorrect and skips justification','no_best_mode_selection_for_confirmation':True})
(F/'freeze.json').write_text(json.dumps(f,indent=2)+'\n');prot=json.loads((R/'payload/protocol.json').read_text());prot.update(stage='generation_full_b_v1',ids=ids,arms=['B1'],conditions=['native_generation1024'],freeze_sha256=sha(F/'freeze.json'));(P/'protocol.json').write_text(json.dumps(prot,indent=2)+'\n')
c=json.loads((R/'payload/B1.json').read_text());c['output']='/data/srer_generation_full_b_v1/outputs/B1';(P/'B1.json').write_text(json.dumps(c,indent=2)+'\n')
s=(R/'screen_b_full_v1/payload/worker.py').read_text().split('start=time.monotonic(); count=0; parity=None')[0]
s+='''from grounded_norm_sft.runtime.ego import NativeGenerator
from grounded_norm_sft.ego.parsers import parse_action
generator=NativeGenerator(model,processor.tokenizer,term,'cuda',max_new_tokens=1024)
start=time.monotonic();count=0
for row in rows:
 path=W/row['sheet_path']
 if sha(path)!=row['sheet_sha256']:raise ValueError('Media hash mismatch')
 with Image.open(path) as im:img=im.convert('RGB')
 ser=serializer.ego('ego_best',row['id'],render_ego_best(row['behaviors']),img)
 if ser.num_visual_tokens!=512:raise ValueError('Visual budget drift')
 best=generator(ser);parsed=parse_action(best['raw']);just=None
 if count==0:
  repeated=generator(ser)
  if best['token_ids']!=repeated['token_ids']:raise ValueError('Native generation repeat mismatch')
  write(a.output/'repeat_check.json',{'passed':True,'same_token_ids':True,'id':row['id']})
 if parsed.valid:
  serj=serializer.ego('ego_justification',row['id'],render_ego_justification(row['behaviors'][parsed.index],row['justifications']),img)
  just=generator(serj)
 record={'id':row['id'],'group_id':row['group_id'],'arm':a.arm,'best':best,'justification':just,'action_index':parsed.index,'action_valid':parsed.valid,'protocol_sha256':sha(protocol),'export_sha256':a.export_sha256,'hardware':acceptance['hardware']}
 write(a.output/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'),record)
 count+=1;print('PROGRESS',a.arm,count,len(rows),'elapsed',time.monotonic()-start,flush=True)
write(a.output/'summary.json',{'status':'complete','arm':a.arm,'n_records':count,'seconds':time.monotonic()-start})
(a.output/'COMPLETE').write_text(sha(a.output/'summary.json')+'\\n')
'''
(P/'worker.py').write_text(s)
m={}
for folder in ['accepted_port','adapters']:
 for p in (old/folder).rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'):m[str(p.relative_to(old))]=sha(p)
for p in P.rglob('*'):
 if p.is_file() and p.name!='manifest.json':m[str(p.relative_to(P))]=sha(p)
(P/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
s=(R/'targeted_full_b_v1/run.py').read_text().replace('srer-targeted-full-b-v1','srer-generation-full-b-v1').replace('srer_targeted_full_b_v1','srer_generation_full_b_v1').replace("check.remote('H-T')","check.remote('B1')")
(F/'run.py').write_text(s)
(F/'budget_admission.json').write_text(json.dumps({'admitted':True,'overall_reserved_after':108.3,'modal_reserved_after':48.3,'reserved_this_run':2.8,'overall_cap':110,'modal_cap':50,'max_gpu_seconds':3600,'no_retries':True},indent=2))
