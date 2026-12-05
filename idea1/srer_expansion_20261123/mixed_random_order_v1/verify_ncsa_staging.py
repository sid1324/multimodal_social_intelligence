from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent;p=root/'payload'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8388608),b''):h.update(chunk)
 return h.hexdigest()
assert sha(p/'manifest.json')==sys.argv[1]
manifest=json.loads((p/'manifest.json').read_text())
for rel,digest in manifest.items():
 if sha(p/rel)!=digest:raise ValueError('Staged file mismatch '+rel)
receipt={'files':len(manifest),'manifest_sha256':sys.argv[1],'all_verified':True,'scientific_training_admitted':False}
(root/'staging_COMPLETE.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
