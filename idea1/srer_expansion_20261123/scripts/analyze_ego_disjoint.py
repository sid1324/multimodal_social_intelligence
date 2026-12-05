"""Admit all frozen cells before scoring; no partial efficacy analysis."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,tarfile,random,math
from transfer_score import score
from transfer_statistics import percentile
S=Path(__file__).resolve().parents[1]; O=S/'ego_source_disjoint_v1'
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text())
def require(ok,msg):
 if not ok: raise ValueError(msg)
def analyze():
 cohort=read(O/'cohort.json'); plan=read(O/'batch_plan.json')['batches']; protocol=read(O/'protocol.json')
 ids={r['id'] for r in cohort}; require(len(ids)==len(cohort)==1026,'Full fixed cohort required')
 require(len({r['group_id'] for r in cohort})==727,'Group count changed')
 require([i for b in plan for i in b['ids']]==[r['id'] for r in cohort],'Partition mismatch')
 predictions={a:[] for a in ['B1','H-T','H-R']}; stable={}; shared=None; receipts=[]; prompts={}
 for b in plan:
  batch=b['batch']; archive=O/f'batch{batch}_results.tar.gz'; receipt=read(O/f'batch{batch}_backup_COMPLETE.json')
  require(sha(archive.read_bytes())==receipt['archive_sha256'],'Archive digest mismatch')
  inputs=(O/f'batches/{batch}/inputs.jsonl').read_bytes(); inputrows=[json.loads(l) for l in inputs.splitlines()]
  require([r['id'] for r in inputrows]==b['ids'],'Input order mismatch')
  with tarfile.open(archive) as t:
   def get(n): return t.extractfile(n).read()
   require(len(t.getnames())==len(set(t.getnames())),'Duplicate archive members')
   require(bool(get(f'srer_expansion_20261123/ego_source_disjoint_v1/batches/{batch}/COMPLETE')),'Missing completion')
   for arm in predictions:
    root=f'srer_expansion_20261123/runs/ego_disjoint_v1/{batch}/{arm}/'
    rawid=get(root+'identity.json'); identity=json.loads(rawid); cfg=read(O/f'batches/{batch}/{arm}.json')
    require(identity['arm']==arm and identity['seed']==17 and identity['dataset']=='egonormia','Wrong experiment')
    require(identity['inputs_sha256']==sha(inputs)==cfg['inputs_sha256'],'Input hash mismatch')
    require(identity['full_cohort_sha256']==sha((O/'cohort.json').read_bytes())==cfg['cohort_sha256'],'Cohort hash mismatch')
    for key in ['acceptance_sha256','export_sha256','validator_sha256']:
     require(identity[key]==cfg[key],f'{key} mismatch')
    require(identity['code_sha256']==sha((S/'scripts/evaluate_ego_disjoint.py').read_bytes()),'Evaluator changed')
    require(identity['validator_sha256']==sha((S/'scripts/replication_validation.py').read_bytes()),'Validator changed')
    invariant={k:v for k,v in identity.items() if k!='inputs_sha256'}
    if arm in stable: require(stable[arm]==invariant,'Within-arm identity changed')
    else: stable[arm]=invariant
    common={k:v for k,v in invariant.items() if k not in ['arm','adapter_file_sha256','checkpoint_sha256','export_sha256']}
    if shared is None: shared=common
    else: require(shared==common,'Unmatched arms or hardware/source lineage')
    raw=get(root+'predictions.jsonl'); progress=json.loads(get(root+'progress.json'))
    require(progress['status']=='complete' and progress['completed']==progress['expected']==len(b['ids']),'Incomplete cell')
    require(sha(raw)==progress['predictions_sha256'],'Prediction digest mismatch')
    rows=[json.loads(l) for l in raw.splitlines()]; require(len(rows)==len(b['ids']) and {r['id'] for r in rows}==set(b['ids']),'Cell ID mismatch')
    for r in rows:
     require(r['identity_sha256']==sha(rawid),'Per-item identity mismatch')
     if r['id'] in prompts: require(prompts[r['id']]==r['prompt_sha256'],'Prompt mismatch across arms')
     else: prompts[r['id']]=r['prompt_sha256']
    predictions[arm].extend(rows); receipts.append({'batch':batch,'arm':arm,'n':len(rows),'identity_sha256':sha(rawid),'predictions_sha256':sha(raw)})
 for arm,rows in predictions.items(): require(len(rows)==1026 and {r['id'] for r in rows}==ids,'Missing full arm')
 # Only now may labels and efficacy be evaluated.
 goldpath=S/'data/transfer_ego1853_gold.jsonl'; allgold=[json.loads(l) for l in goldpath.read_text().splitlines()]; gold=[r for r in allgold if r['id'] in ids]
 groups={r['id']:r['group_id'] for r in cohort}; require(len(gold)==1026 and all(groups[r['id']]==r['group_id'] for r in gold),'Gold binding mismatch')
 scored={a:score('egonormia',gold,r) for a,r in predictions.items()}
 for a,rows in scored.items(): require(all(math.isfinite(r['score']) and 0<=r['score']<=1 for r in rows),'Invalid score')
 comparisons={}
 for base in ['B1','H-R']:
  target={r['id']:r['score'] for r in scored['H-T']}; baseline={r['id']:r['score'] for r in scored[base]}; grouped=defaultdict(list)
  for i in sorted(ids):grouped[groups[i]].append(target[i]-baseline[i])
  totals=[(sum(grouped[g]),len(grouped[g])) for g in sorted(grouped)];rng=random.Random(protocol['bootstrap_seed']);draws=[]
  for _ in range(protocol['bootstrap_replicates']):
   sample=rng.choices(totals,k=len(totals));draws.append(sum(v for v,n in sample)/sum(n for v,n in sample))
  draws.sort();point=sum(v for v,n in totals)/1026
  comparisons['H-T minus '+base]={'difference':point,'ci97_5_two_tests':[percentile(draws,.0125),percentile(draws,.9875)],'ci99_375_eight_tests':[percentile(draws,.003125),percentile(draws,.996875)],'reps':40000,'seed':20261125,'n_items':1026,'n_groups':727,'higher_is_better':True}
 output=O/'analysis_v1';require(not output.exists(),'Refusing overwrite');output.mkdir()
 result={'admission':'all27cells_verified','means':{a:sum(r['score'] for r in rows)/1026 for a,rows in scored.items()},'parse_valid_counts':{a:sum(r['parse_valid'] for r in rows) for a,rows in scored.items()},'comparisons':comparisons,'limitations':protocol['limitations'],'exposure':protocol['exposure'],'scope':'Fixed single-seed checkpoints; source sampling uncertainty only; matched A100 evaluation, no pooling'}
 for a,rows in scored.items():(output/(a+'_scores.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
 (output/'admission.json').write_text(json.dumps({'cells':receipts,'stable_identities':stable,'gold_sha256':sha(goldpath.read_bytes()),'protocol_sha256':sha((O/'protocol.json').read_bytes()),'analysis_source_sha256':sha(Path(__file__).read_bytes())},indent=2))
 (output/'results.json').write_text(json.dumps(result,indent=2));(output/'COMPLETE').write_text(sha((output/'results.json').read_bytes())+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__': analyze()
