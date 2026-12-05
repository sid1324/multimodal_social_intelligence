"""Storage-only resume checks. No model computation or scientific-policy changes."""
from pathlib import Path
import json,hashlib

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify_snapshot(root, manifest_arm):
 root=Path(root);saved=manifest_arm['saved_files']
 if manifest_arm['identity'] is None:
  if root.exists():raise ValueError('New arm output unexpectedly exists')
  return set()
 if not root.is_dir() or digest(root/'identity.json')!=manifest_arm['identity_sha256']:raise ValueError('Saved identity changed')
 actual={p.name for p in root.glob('*.json') if p.name not in ['identity.json','summary.json']}
 if actual!=set(saved):raise ValueError('Snapshot file set changed; another writer or incomplete archive')
 for name,h in saved.items():
  if digest(root/name)!=h:raise ValueError('Saved output changed: '+name)
 return set(saved)
def open_output(root, identity, manifest):
 root=Path(root)
 if identity['hardware']!=manifest['shared_hardware'] or identity['source']!=manifest['source']:raise ValueError('Resumed hardware/source mismatch')
 arm=identity['training']['arm']; prior=manifest['arms'][arm]
 verify_snapshot(root,prior)
 if prior['identity'] is not None:
  if identity!=prior['identity']:raise ValueError('Resumed full identity differs')
 else:
  root.mkdir(parents=True,exist_ok=False)
  (root/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
