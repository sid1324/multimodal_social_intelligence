from pathlib import Path
import hashlib,json,datetime
r=Path('/content/norms-study/final_study_20261120')
def verified(p):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==p.with_name(p.name+'.sha256').read_text().split()[0],str(p);return json.loads(b)
cohort=r.parent/'multimodal_social_intelligence/grounded_norm_sft/provenance/egonormia_eval_ids_v1.json'
assert hashlib.sha256(cohort.read_bytes()).hexdigest()=='51d2b3b34712b5e04f423b3bf01373c4b2b4bf7b8add3776db7a693792c9a079'
ids=set(json.loads(cohort.read_text())['diagnostic_ids']);rows=[]
for arm in ['curriculum','mixture']:
 p=r/f'runs/colab_ego_diag_{arm}_43_v1'
 if not (p/'identity.json').exists():rows.append(dict(arm=arm,state='not_initialized'));continue
 identity=verified(p/'identity.json');primary=verified(r/f'runs/colab_ego_{arm}_43_v1/manifest.json')
 assert primary['complete'] and primary['predicted']==400
 assert identity['primary_manifest_sha256']==hashlib.sha256((r/f'runs/colab_ego_{arm}_43_v1/manifest.json').read_bytes()).hexdigest()
 for k in ['arm','seed','media_sha256','profile_sha256','checkpoint_sha256','training_receipt_sha256']:assert identity[k]==primary['identity'][k],k
 assert identity['protocol']=='h1_ego_diag32_v1' and identity['cohort']=='diag32'
 seen=set();pending=0
 for f in (p/'items').glob('*.json'):
  if not f.with_name(f.name+'.sha256').exists():pending+=1;continue
  v=verified(f);i=v['id'];assert i in ids and i not in seen and f.stem==hashlib.sha256(i.encode()).hexdigest()[:32];seen.add(i)
 rows.append(dict(arm=arm,verified_items=len(seen),pending_sidecars=pending,failure_count=len(list((p/'failures').glob('*.json'))),complete_manifest=(p/'manifest.json').exists()))
print(json.dumps(dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,scope='Live identity and item integrity only; no partial efficacy scoring')))
