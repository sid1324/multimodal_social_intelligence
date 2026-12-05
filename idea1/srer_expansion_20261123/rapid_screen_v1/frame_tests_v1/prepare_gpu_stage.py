"""Prepare only. This script cannot launch compute."""
from pathlib import Path
import json,hashlib,shutil,datetime
F=Path(__file__).resolve().parent;R=F.parent;S=R.parent;P=F/'payload'
manifest=json.loads((F/'media_manifest.json').read_text());assert (F/'MEDIA_COMPLETE').read_text().strip()==hashlib.sha256((F/'media_manifest.json').read_bytes()).hexdigest()
# Smaller fixed first16 Screen-A cohort for a bounded frame diagnostic, before frame outcomes.
ids=json.loads((F/'design.json').read_text())['ids'][:16];byid={r['id']:r for r in manifest['records']};old=S/'completion_control_v1/payload';original={r['id']:r for r in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())};P.mkdir(exist_ok=True)
rows=[]
for i in ids:
 row=original[i].copy();row['frame_variants']=byid[i]['variants'];rows.append(row)
 for v in row['frame_variants'].values():
  src=F/v['path'];assert hashlib.sha256(src.read_bytes()).hexdigest()==v['sha256'];dst=P/v['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
(P/'inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
freeze={'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ids':ids,'scope':'16-case exposed Screen-A frame diagnostic only','conditions':['uniform8','offset0','offset1','offset2','offset3','uniform16','uniform32'],'T5':'equal-weight geometric aggregation of four offset distributions, each with8frames','T6':'8vs16vs32frames atsame1024x512sheet/512visualtokens; temporalcoverage andper-framepixelresolutiontradeoff, notpureframecount','checkpoint':'B1','labels_used_for_sampling':False,'no_change_to_full_B':True,'budget':'pending reconciliation; NO GPU launch by this script'}
(F/'gpu_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
prot=json.loads((R/'payload/protocol.json').read_text());prot.update(stage='frame_tests_v1',ids=ids,arms=['B1'],conditions=freeze['conditions'],freeze_sha256=hashlib.sha256((F/'gpu_freeze.json').read_bytes()).hexdigest());(P/'protocol.json').write_text(json.dumps(prot,indent=2)+'\n')
c=json.loads((R/'payload/B1.json').read_text());c['output']='/data/srer_frame_tests_v1/outputs/B1';(P/'B1.json').write_text(json.dumps(c,indent=2)+'\n')
refs={}
for p in (R/'full_stage/download/outputs/B1').glob('*.json'):
 r=json.loads(p.read_text())
 if r.get('condition')=='clean' and r.get('id') in ids:refs[r['id']]=r
assert len(refs)==16;(P/'references.json').write_text(json.dumps(refs)+'\n')
s=(R/'full_stage/payload/worker.py').read_text().replace('Serializer(processor,visual_range=(512,512))','Serializer(processor,visual_range=(512,512),max_tokens=2048)')
s=s.replace("for condition in ('clean','mismatch','blank','text'):","for condition in ('uniform8','offset0','offset1','offset2','offset3','uniform16','uniform32'):")
s=s.replace("path=W/(row['donor_sheet_path'] if condition=='mismatch' else row['sheet_path'])","variant=row['frame_variants'][condition]\n  path=P/variant['path']").replace("digest=row['donor_sha256'] if condition=='mismatch' else row['sheet_sha256']","digest=variant['sha256']")
s=s.replace("user=user_text(row,action,condition=='text')","user=user_text(row,action,False).replace('eight frames sampled','sixteen frames sampled' if condition=='uniform16' else 'thirty-two frames sampled' if condition=='uniform32' else 'eight frames sampled')").replace('len(rows)*4','len(rows)*7')
needle="  write(a.output/(hashlib.sha256((row['id']+condition).encode()).hexdigest()+'.json'),record)"
s=s.replace(needle,'''  record['frame_indices']=variant['indices']
  record['frame_count']=variant['frames']
  record['sheet_sha256']=variant['sha256']
  if condition=='uniform8':
   reference=json.loads((P/'references.json').read_text())[row['id']]
   if record['hardware']!=reference['hardware'] or record['export_sha256']!=reference['export_sha256']:raise ValueError('Baseline identity drift')
   errors=[]
   for c,p in zip(record['scores'],reference['scores']):
    if c['prompt_sha256']!=p['prompt_sha256'] or c['candidate_tokens']!=p['candidate_tokens']:raise ValueError('Baseline serialization drift')
    errors.extend(abs(x-y) for x,y in zip(c['sum_logprobs'],p['sum_logprobs']))
   if max(errors)>.001:raise ValueError('Baseline numerical drift')
   record['clean_repeat_max_error']=max(errors)
'''+needle)
(P/'worker.py').write_text(s)
m={}
for folder in ['accepted_port','adapters']:
 for f in (old/folder).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.'):m[str(f.relative_to(old))]=hashlib.sha256(f.read_bytes()).hexdigest()
for f in P.rglob('*'):
 if f.is_file() and f.name!='manifest.json':m[str(f.relative_to(P))]=hashlib.sha256(f.read_bytes()).hexdigest()
(P/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
s=(R/'prompt_tests_v2/run.py').read_text().replace('srer-prompt-tests-v2','srer-frame-tests-v1').replace('srer_prompt_tests_v2','srer_frame_tests_v1').replace('timeout=1200','timeout=1500').replace('timeout=1100','timeout=1400')
# Enforce an explicit reconciled budget receipt before any call.
s=s.replace(" (ROOT/'launch.lock').mkdir()"," budget=json.loads((ROOT/'budget_admission.json').read_text())\n if not budget['admitted'] or budget['overall_reserved_after']>100 or budget['modal_reserved_after']>50:raise RuntimeError('Budget not admitted')\n (ROOT/'launch.lock').mkdir()")
(F/'run.py').write_text(s)
(F/'PREPARED.json').write_text(json.dumps({'gpu_launched':False,'ids':ids,'variants':len(ids)*7,'budget_admission_required':True},indent=2)+'\n')
print('Frame GPU stage prepared; explicit budget gate remains closed')
