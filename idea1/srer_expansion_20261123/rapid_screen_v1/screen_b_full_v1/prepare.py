import json,hashlib,shutil,datetime
from pathlib import Path
F=Path(__file__).resolve().parent;R=F.parent;P=F/'payload';P.mkdir(exist_ok=True);old=R.parent/'completion_control_v1/payload'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
splits=json.loads((R/'splits.json').read_text());plan=json.loads((R/'screen_plan.json').read_text());priorids=plan['cohorts']['B'];fullids=splits['B'];newids=[i for i in fullids if i not in priorids];bridge=priorids[:2];runids=bridge+newids
assert len(fullids)==518 and len(priorids)==64 and len(newids)==454
freeze={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'exploratory extension of previously exposed Screen-B; not independent confirmation','full_ids':fullids,'prior64_ids':priorids,'new454_ids':newids,'bridge_ids':bridge,'source_groups':splits['groups_B'],'arms':['B1','H-R'],'selections':['sequential','joint'],'baseline_definition':'sequential greedy action then justification conditioned on chosen action; NOT unconditional independent justification','primary_gate':{'contrast':'H-R joint minus B1 sequential joint-correct accuracy','go':'>=0.06: freeze recipe and identify independent confirmation data; no automatic reuse of overlapping leftovers','no_go':'<=0.03: no confirmatory efficacy launch','intermediate':'0.03<gain<0.06: inconclusive screening; no automatic confirmation'},'additional_diagnostics':['checkpoint gain under sequential selection','joint gain within B1','joint gain within H-R','interaction on additive accuracy scale','action accuracy','justification accuracy','same-index pair rate','joint rescues and regressions','diagonal-only decoding diagnostic, not eligible for selection'],'report_strata':['full518','new454','previous64'],'statistics':'paired source-cluster bootstrap 20000 draws;95percent descriptive and99percent five-contrast family intervals; no seed robustness','recipe_policy':'no new hyperparameters or prompt changes; frozen prior score function; do not choose new method on B','limitations':['same-index structural cue in action-justification options','prior benchmark exposure','source IDs are recorded group keys, not newly validated original-video metadata']}
save(F/'freeze.json',freeze)
rows={r['id']:r for r in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())}
(P/'inputs.jsonl').write_text(''.join(json.dumps(rows[i])+'\n' for i in runids))
for i in runids:
 r=rows[i];src=old/'media'/r['sheet_path'];assert sha(src)==r['sheet_sha256'];dst=P/'media'/r['sheet_path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
prot=json.loads((R/'full_stage/payload/protocol.json').read_text());prot.update(stage='screen_b_full_clean_only',ids=runids,arms=['B1','H-R'],conditions=['clean'],freeze_sha256=sha(F/'freeze.json'));save(P/'protocol.json',prot)
s=(R/'full_stage/payload/worker.py').read_text().replace("for condition in ('clean','mismatch','blank','text'):","for condition in ('clean',):").replace("len(rows)*4","len(rows)")
# No donor field is accessed in clean branch; scientific scoring and prompts unchanged.
(P/'worker.py').write_text(s)
for arm in ['B1','H-R']:
 c=json.loads((R/'payload'/f'{arm}.json').read_text());c['output']='/data/srer_screen_b_full_v1/outputs/'+arm;save(P/f'{arm}.json',c)
m={}
for folder in ['accepted_port','adapters']:
 for f in (old/folder).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.'):m[str(f.relative_to(old))]=sha(f)
for f in P.rglob('*'):
 if f.is_file() and f.name!='manifest.json':m[str(f.relative_to(P))]=sha(f)
save(P/'manifest.json',m)
# Prior completed-run reservations replaced by conservative runtime-based bounds, not invoices.
rate=.000542+4*.0000131+48*.00000222
screen_receipts=json.loads((R/'full_stage/remote_pipeline_receipt.json').read_text())
prior_runtime=sum(x['seconds'] for x in screen_receipts);pilot=json.loads((R.parent/'videonorms_training_pilot_v1/COMPLETE.json').read_text())
assert pilot['terminal_receipt']['status']=='complete' and pilot['app_state']['state']=='stopped'
budget={'pricing_source':'https://modal.com/pricing','actual_invoice_known':False,'previous_overall_reserved':99.9,'release_preflight':.5,'release_completed_screen':3.8,'release_completed_pilot':1.6,'retained_preflight_bound':.5,'retained_screen_bound':6.,'retained_pilot_bound':2.5,'screen_resource_estimate':prior_runtime*rate,'pilot_resource_estimate':pilot['terminal_receipt']['seconds']*rate,'new_bound':5.8,'new_gpu_timeout_seconds':3600,'new_gpu_calls':2,'new_max_gpu_cpu_memory':2*3600*rate,'cpu_parent_bound':.18,'overall_reserved_after':99.9-.5-3.8-1.6+5.8,'modal_reserved_after':39.9-.5-3.8-1.6+5.8,'overall_cap':100,'modal_cap':50}
assert budget['screen_resource_estimate']+.3<6 and budget['pilot_resource_estimate']+.4<2.5
assert budget['overall_reserved_after']<=100
save(F/'budget.json',budget)
# All prior hashes retained, cached records are reused verbatim, never overwritten.
cache={}
for arm in ['B1','H-R']:
 for f in (R/'full_stage/download/outputs'/arm).glob('*.json'):
  d=json.loads(f.read_text())
  if d.get('condition')=='clean' and d.get('id') in priorids:cache[str(f.resolve())]=sha(f)
assert len(cache)==128
save(F/'prior_cache_hashes.json',cache)
print(json.dumps({'full':len(fullids),'new':len(newids),'repeat_checks':len(bridge),'budget':budget},indent=2))
