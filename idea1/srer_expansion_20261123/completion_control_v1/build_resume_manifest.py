"""Requires a terminal control-plane receipt and verified saved records. No launch."""
from pathlib import Path
import argparse,json,hashlib
from record_contract import validate_record
P=Path(__file__).resolve().parent
APP='ap-xqZr1FvST07Aj08Z4Aktcq'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def terminal_receipt(apps):
 rows=[r for r in apps if r.get('app_id')==APP]
 if len(rows)!=1 or rows[0].get('state')!='stopped' or int(rows[0].get('tasks',-1))!=0:
  raise ValueError('Original app must be authoritatively stopped with zero tasks; missing/unknown is not terminal')
 return rows[0]
def build(snapshot,app_receipt):
 terminal=terminal_receipt(json.loads(app_receipt.read_text()))
 payload=P/'payload';rows=[json.loads(l) for l in (payload/'inputs.jsonl').read_text().splitlines()];ids={r['id']:r for r in rows}
 if len(rows)!=1026 or len(ids)!=1026:raise ValueError('Cohort drift')
 out={'original_app':terminal,'app_receipt_sha256':sha(app_receipt),'protocol_sha256':sha(payload/'protocol.json'),'original_worker_sha256':sha(payload/'worker.py'),'arms':{},'shared_hardware':None,'source':None}
 for arm in ['B1','H-T','H-R']:
  root=snapshot/arm;cfg=json.loads((payload/(arm+'.json')).read_text()); saved={}; identity=None
  if root.exists():
   ip=root/'identity.json'
   if not ip.exists():raise ValueError('Output directory without identity; preserve and diagnose')
   identity=json.loads(ip.read_text())
   if identity['config_sha256']!=sha(payload/(arm+'.json')) or identity['protocol_sha256']!=out['protocol_sha256'] or identity['export_sha256']!=cfg['export_sha256']:raise ValueError('Identity mismatch')
   if out['shared_hardware'] is None:out['shared_hardware']=identity['hardware'];out['source']=identity['source']
   if identity['hardware']!=out['shared_hardware'] or identity['source']!=out['source']:raise ValueError('Cross-arm tier/source mismatch')
   for f in sorted(root.glob('*.json')):
    if f.name in ['identity.json','summary.json']:continue
    r=json.loads(f.read_text())
    if r['id'] not in ids or f.stem!=hashlib.sha256(r['id'].encode()).hexdigest():raise ValueError('Unknown item/file binding')
    validate_record(r,ids[r['id']],arm,cfg['export_sha256'],out['protocol_sha256'])
    if r['hardware']!=identity['hardware']:raise ValueError('Per-item hardware mismatch')
    saved[f.name]=sha(f)
   if (root/'COMPLETE').exists():
    if len(saved)!=1026 or (root/'COMPLETE').read_text().strip()!=sha(root/'summary.json'):raise ValueError('False complete marker')
    summary=json.loads((root/'summary.json').read_text())
    if summary['status']!='complete' or summary['n']!=1026 or summary['arm']!=arm:raise ValueError('False completion summary')
  out['arms'][arm]={'identity':identity,'identity_sha256':sha(root/'identity.json') if identity else None,'saved_files':saved,'n_completed':len(saved),'n_remaining':1026-len(saved),'complete_marker_present':(root/'COMPLETE').exists()}
 if out['shared_hardware'] is None:raise ValueError('No verified completed record tier; not a checkpoint resume')
 if not any(v['n_remaining'] for v in out['arms'].values()):raise ValueError('All work complete: do not launch recovery')
 out['snapshot_files']={str(f.relative_to(snapshot)):sha(f) for f in sorted(snapshot.rglob('*')) if f.is_file()}
 return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--app-receipt',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('Refusing manifest overwrite')
 result=build(a.snapshot,a.app_receipt);a.output.write_text(json.dumps(result,indent=2)+'\n');print({k:v['n_remaining'] for k,v in result['arms'].items()})
