import json,hashlib,sys
from pathlib import Path
S=Path(__file__).resolve().parents[1];O=S/'ego_source_disjoint_v1';batch=sys.argv[1];plan=json.loads((O/'batch_plan.json').read_text());ids=next(b['ids'] for b in plan['batches'] if b['batch']==batch)
base={r['id']:r for r in map(json.loads,(S/'data/transfer_ego1853_inputs.jsonl').read_text().splitlines())};receipt={r['id']:r for r in json.loads((O/'media_receipt.json').read_text())};rows=[]
for i in ids:
 p=O/'sheets'/(i+'.json')
 if not p.exists():raise SystemExit('BATCH_NOT_READY '+i)
 m=json.loads(p.read_text());assert m['remote_verified'] and m['source_sha256']==receipt[i]['expected_sha256']
 r={k:base[i][k] for k in ['id','group_id','behaviors','justifications','sensible_user_text_sha256']};r.update(sheet_path=m['sheet_path'],sheet_sha256=m['sheet_sha256'],source_sha256=m['source_sha256'],decode_protocol=m['protocol'],media_status='hash_verified_source_disjoint');rows.append(r)
D=O/'batches'/batch;D.mkdir(parents=True,exist_ok=True);p=D/'inputs.jsonl';content=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
if p.exists() and p.read_text()!=content:raise ValueError('Frozen batch differs')
p.write_text(content);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
remote='/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123'
for arm in ['B1','H-T','H-R']:
 c=json.loads((S/'replication_normlens_v1'/(arm+'_ncsa_test.json')).read_text());c.update(dataset='egonormia',inputs=remote+'/ego_source_disjoint_v1/batches/'+batch+'/inputs.jsonl',inputs_sha256=sha(p),output=remote+'/runs/ego_disjoint_v1/'+batch+'/'+arm,cohort_sha256=sha(O/'cohort.json'),validator_sha256=sha(S/'scripts/replication_validation.py'))
 c.pop('validation_module_sha256',None);c.pop('max_seconds',None)
 (D/(arm+'.json')).write_text(json.dumps(c,indent=2)+'\n')
print('BATCH_READY',batch,len(rows))
