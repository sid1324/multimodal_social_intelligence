from pathlib import Path
import json,hashlib,ast
P=Path(__file__).resolve().parent;D=P/'payload'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
rows=[json.loads(l) for l in (D/'inputs.jsonl').read_text().splitlines()]
assert len(rows)==1026 and len({r['id'] for r in rows})==1026
assert [r['id'] for r in rows]==json.loads((D/'protocol.json').read_text())['ids']
for r in rows:
 p=D/'media'/r['sheet_path'];assert p.is_file(),str(p)
 assert sha(p)==r['sheet_sha256'],str(p)
for arm in ['B1','H-T','H-R']:
 c=json.loads((D/(arm+'.json')).read_text());assert c['arm']==arm
 assert sha(D/'adapters'/arm/'export_report.json')==c['export_sha256']
for p in [P/'run.py',D/'worker.py']:ast.parse(p.read_text())
manifest={str(f.relative_to(D)):sha(f) for f in sorted(D.rglob('*')) if f.is_file() and f.name not in ('manifest.json','.DS_Store') and not f.name.startswith('._') and '__pycache__' not in f.parts}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(P/'preflight_COMPLETE.json').write_text(json.dumps({'sheets':1026,'all_hashes_verified':True,'manifest_sha256':sha(D/'manifest.json'),'worker_sha256':sha(D/'worker.py'),'run_sha256':sha(P/'run.py'),'status':'local acceptance only; GPU not started'},indent=2)+'\n')
print('PASS1026 images, all3 original exports, fixed cohort, manifest and Python syntax')
