"""Execute frozen scientific worker with audited storage-only resume substitutions."""
import argparse,json,hashlib,sys
from pathlib import Path
from resume_storage import verify_snapshot
ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
manifest=json.loads(Path('/recovery/resume_manifest.json').read_text());cfg=json.loads(Path(args.config).read_text());arm=cfg['arm']
source_path=Path('/payload/worker.py');source=source_path.read_text()
if hashlib.sha256(source_path.read_bytes()).hexdigest()!=manifest['original_worker_sha256']:raise ValueError('Original worker source changed')
completed=verify_snapshot(cfg['output'],manifest['arms'][arm])
if manifest['arms'][arm]['n_remaining']==0:
 if not manifest['arms'][arm]['complete_marker_present']:raise ValueError('Missing original completion marker')
 print('ALREADY_COMPLETE',arm,flush=True);raise SystemExit(0)
old="a.output.mkdir(parents=True,exist_ok=False)\nwrite(a.output/'identity.json',{'config_sha256':sha(args.config),'protocol_sha256':sha(protocol),'export_sha256':a.export_sha256,'source':acceptance['source_sha256'],'training':lineage,'hardware':acceptance['hardware']})"
new="from resume_storage import open_output\nopen_output(a.output,{'config_sha256':sha(args.config),'protocol_sha256':sha(protocol),'export_sha256':a.export_sha256,'source':acceptance['source_sha256'],'training':lineage,'hardware':acceptance['hardware']},RESUME_MANIFEST)"
if source.count(old)!=1:raise ValueError('Output boundary changed')
source=source.replace(old,new)
oldloop="for row in rows:\n path=W/row['sheet_path']"
newloop="for row in rows:\n filename=hashlib.sha256(row['id'].encode()).hexdigest()+'.json'\n if filename in COMPLETED_FILES:\n  count+=1\n  continue\n if (a.output/filename).exists():raise ValueError('Unexpected concurrent output')\n path=W/row['sheet_path']"
if source.count(oldloop)!=1:raise ValueError('Inference loop boundary changed')
source=source.replace(oldloop,newloop)
# Everything after per-item input loading through native generation/scoring remains byte-identical.
original=source_path.read_text(); scientific=original.split(" path=W/row['sheet_path']",1)[1]
if source.split(" path=W/row['sheet_path']",1)[1]!=scientific:raise ValueError('Scientific tail changed')
sys.argv=['/payload/worker.py','--config',args.config]
exec(compile(source,str(source_path),'exec'),{'__name__':'__main__','RESUME_MANIFEST':manifest,'COMPLETED_FILES':completed})
