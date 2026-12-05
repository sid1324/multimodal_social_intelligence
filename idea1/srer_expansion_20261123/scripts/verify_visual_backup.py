from pathlib import Path
import tarfile,json,hashlib,sys
s=Path(__file__).resolve().parents[1];o=s/'visual_dependence_v1';sha=lambda b:hashlib.sha256(b).hexdigest();a=o/'results.tar.gz';expected=sys.argv[1];assert sha(a.read_bytes())==expected
ids=json.loads((o/'protocol.json').read_text())['selected_development_ids'];n=0
with tarfile.open(a) as t,tarfile.open(s/'normalized_probe_v1/results.tar.gz') as old:
 def get(p):return t.extractfile(p).read()
 for arm in ['B1','H-T','H-R']:
  root=f'srer_expansion_20261123/runs/visual_dependence_v1/full/{arm}/';sm=json.loads(get(root+'summary.json'));ident=json.loads(get(root+'identity.json'));assert sm['status']=='complete' and sm['n']==32;assert get(root+'COMPLETE').decode().strip()==sha(get(root+'summary.json'));assert sm['identity_sha256']==sha(get(root+'identity.json'))
  for key,p in [('config_sha256',o/f'{arm}_full.json'),('script_sha256',s/'scripts/run_visual_dependence.py'),('core_sha256',s/'scripts/visual_dependence_core.py'),('protocol_sha256',o/'protocol.json')]:assert ident[key]==sha(p.read_bytes())
  for i in ids:
   r=json.loads(get(root+i+'.json'));before=json.load(old.extractfile(f'runs/normalized_probe_v1/full/{arm}/{i}.json'));assert r['example_id']==i and r['clean_repeat_exact'];assert r['conditions']['clean']['answer']['answer_logits']==before['clean']['answer_logits'];n+=1
 out=json.loads(get('srer_expansion_20261123/visual_dependence_v1/analysis.json'));(o/'analysis.json').write_text(json.dumps(out,indent=2))
(o/'backup_COMPLETE.json').write_text(json.dumps({'archive_sha256':expected,'records_verified':n,'all_clean_logits_equal_prior_same_hardware_probe':True},indent=2));print(json.dumps({a:{k:v['mean'] for k,v in b.items()} for a,b in out['arms'].items()}))
