import hashlib,json,tarfile,shutil
from pathlib import Path
W=Path('/scratch/bjuv/ssingh40/mml_final_20261120');S=W/'srer_expansion_20261123';O=S/'replication_normlens_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
manifest=json.loads((O/'archive_manifest.json').read_text())
for name,digest in manifest.items():
 p=O/'checkpoint_archives'/name
 if sha(p)!=digest:raise ValueError('Archive mismatch '+name)
 print('HASH_OK',name,flush=True)
 with tarfile.open(p,'r|gz') as t:
  for m in t:
   rel=Path(m.name)
   if rel.is_absolute() or '..' in rel.parts or rel.parts[:3] not in {('srer_expansion_20261123','runs','aws_continuation_attempt3'),('srer_expansion_20261123','runs','aws_hr_recovery1')} or not(m.isfile() or m.isdir()):raise ValueError('Unsafe archive member '+m.name)
   dest=W/rel
   if m.isdir():dest.mkdir(parents=True,exist_ok=True);continue
   dest.parent.mkdir(parents=True,exist_ok=True)
   with t.extractfile(m) as f:
    if dest.exists():
     h=hashlib.sha256()
     for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
     if sha(dest)!=h.hexdigest():raise ValueError('Existing file conflict '+str(dest))
    else:
     tmp=dest.with_name(dest.name+'.staging')
     with tmp.open('wb') as g:shutil.copyfileobj(f,g)
     tmp.rename(dest)
 print('EXTRACT_OK',name,flush=True)
(O/'checkpoint_archives'/'COMPLETE').write_text(json.dumps(manifest,sort_keys=True)+'\n')
print('STAGING_COMPLETE',flush=True)
