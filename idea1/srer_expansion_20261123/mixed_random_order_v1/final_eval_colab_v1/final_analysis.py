from pathlib import Path
import json,hashlib,tarfile,sys
P=Path(__file__).resolve().parent
from permutation_scoring import predict
from analyze_single_seed import analyze
inputs=json.loads((P/'inputs.json').read_text());expected={r['id'] for r in inputs};groups={r['id']:r['group_id'] for r in inputs};assert len(expected)==918 and len(set(groups.values()))==711
ad=json.loads((P/'parallel_shards_admission.json').read_text());audit=json.loads((P/'adapter_audit.json').read_text());records={};identities=[]
def add(d):
 if 'rotations' not in d:return
 k=d['arm'],d['id'];assert k not in records and d['id'] in expected
 pred=predict(d['rotations']);assert all(pred[k]==d['prediction'][k] for k in ['canonical_action','canonical_justification']);assert max(abs(x-y) for a,b in zip(pred['joint_probability'],d['prediction']['joint_probability']) for x,y in zip(a,b))<1e-12;records[k]=d
# Both Modal terminal receipts plus independent local backups required.
for shard in [1,2]:
 receipt=json.loads((P/'modal_shard_backups'/f'{shard}.COMPLETE.json').read_text());assert receipt['scientific_complete']
 root=P/'modal_shard_backups'/str(shard)
 for rel,h in receipt['artifact_hashes'].items():assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==h
 for f in root.glob('results_*/*.json'):
  d=json.loads(f.read_text())
  if f.name=='identity.json':identities.append(d)
  add(d)
# Admit only the final, fully hash-verified AWS snapshot.
final=None
for f in sorted((P/'parallel_backups').glob('*.tar.gz'),reverse=True):
 marker=f.with_suffix('.COMPLETE.json')
 if marker.exists() and json.loads(marker.read_text()).get('scientific_complete'):final=f;break
assert final is not None,'AWS final verified archive not yet available'
assert hashlib.sha256(final.read_bytes()).hexdigest()==json.loads(final.with_suffix('.COMPLETE.json').read_text())['archive_sha256']
with tarfile.open(final) as t:
 manifest=json.load(t.extractfile('snapshot_manifest.json'));assert 'SHARD_COMPLETE.json' in manifest
 for name,h in manifest.items():
  data=t.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==h;d=json.loads(data)
  if name.endswith('/identity.json'):identities.append(d)
  add(d)
assert set(records)=={(a,i) for a in ['baseline','random'] for i in expected}
assert len(identities)==6
for d in identities:
 assert d['adapter_sha256']==audit[d['arm']]['sha256'];assert d['worker_sha256']==ad['worker_sha256'];assert d['inputs_sha256']==ad['inputs_sha256'];assert d['gpu']=='NVIDIA L40S'
assert json.loads((P/'cross_provider_parity.json').read_text())['passed']
# Open gold only after all 1,836 predictions and identities are admitted.
gold={r['id']:r for r in map(json.loads,(P.parents[1]/'data/transfer_ego1853_gold.jsonl').read_text().splitlines())};rows=[]
for r in inputs:
 i=r['id'];g=gold[i];assert g['group_id']==groups[i];row={'seed':17,'item_id':i,'group_id':groups[i]}
 for arm in ['baseline','random']:
  pred=records[arm,i]['prediction'];row[arm+'_correct']=int((pred['canonical_action'],pred['canonical_justification'])==(g['correct_idx'],g['correct_idx']))
 rows.append(row)
result=analyze(rows,[r['id'] for r in inputs],[17]);result['counts']={a:sum(r[a+'_correct'] for r in rows) for a in ['baseline','random']};result['accuracy']={a:n/918 for a,n in result['counts'].items()};result['matched_discordance']={'random_wins':sum(r['random_correct']>r['baseline_correct'] for r in rows),'baseline_wins':sum(r['baseline_correct']>r['random_correct'] for r in rows)};result['secondary_endpoints']='Not completed for this final matched pair';result['AWS_archive']=str(final);result['identity_verified']=True
(P/'final_primary_records.json').write_text(json.dumps(rows,indent=2));(P/'final_primary_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
