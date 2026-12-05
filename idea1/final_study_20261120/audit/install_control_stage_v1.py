from pathlib import Path
import zipfile,hashlib,json
root=Path('/content/norms-study/final_study_20261120')
with zipfile.ZipFile('/content/control_stage_v1.zip') as z:
 manifest=json.loads(z.read('manifest.json'))
 staged=[]
 for name,digest in manifest.items():
  relative=Path(name)
  if relative.is_absolute() or '..' in relative.parts or relative.parts[0] not in ('scripts','data'):
   raise ValueError('Unsafe staging path')
  data=z.read(name)
  if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Bundle checksum failed')
  target=root/relative
  if target.is_symlink():raise ValueError('Symlink target refused')
  if target.exists() and target.read_bytes()!=data:raise ValueError('Existing different file refused: '+name)
  staged.append((target,data,digest))
 for target,data,digest in staged:
  target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():
   with target.open('xb') as f:f.write(data)
  assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
 print(json.dumps({'status':'staged_hash_verified','files':len(staged),'training_started':False,'manifest':manifest}))
