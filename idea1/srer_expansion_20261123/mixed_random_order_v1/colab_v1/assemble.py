from pathlib import Path
import hashlib,json,os
r=Path('/content/srer-matched-v1');m=json.loads(Path('/content/upload_manifest.json').read_text());h=hashlib.sha256()
assert not (r/'UPLOAD_COMPLETE.json').exists()
with (r/'payload.assembling').open('wb') as out:
 for part in m['parts']:
  data=(r/part['name']).read_bytes();assert hashlib.sha256(data).hexdigest()==part['sha256'];out.write(data);h.update(data)
assert h.hexdigest()==m['sha256']
os.replace(r/'payload.assembling',r/'payload.tar.gz')
(r/'UPLOAD_COMPLETE.json').write_text(json.dumps(m))
print({'verified_parts':len(m['parts']),'bytes':m['bytes'],'sha256':h.hexdigest()})
