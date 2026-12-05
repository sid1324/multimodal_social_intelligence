import json,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parent;F=R/'full_stage';P=F/'payload';P.mkdir(parents=True,exist_ok=True)
old=R.parent/'completion_control_v1/payload';checks=R/'preflight_download/preflight'
for arm in ['B1','H-T','H-R']:
 s=json.loads((checks/arm/'summary.json').read_text());assert s['status']=='complete' and s['n_records']==8 and max(s['parity']['direct_cached_max_abs'],s['parity']['repeat_max_abs'])<=.001
 assert (checks/arm/'COMPLETE').read_text().strip()==hashlib.sha256((checks/arm/'summary.json').read_bytes()).hexdigest()
plan=json.loads((R/'screen_plan.json').read_text());ids=plan['cohorts']['A']+plan['cohorts']['B']
rows={r['id']:r for r in map(json.loads,(old/'inputs.jsonl').read_text().splitlines())};selected=[]
for i in ids:
 r=rows[i].copy();same_split=plan['cohorts']['A'] if i in plan['cohorts']['A'] else plan['cohorts']['B']
 donor=rows[same_split[(same_split.index(i)+1)%len(same_split)]];assert donor['group_id']!=r['group_id']
 r.update(donor_id=donor['id'],donor_sheet_path=donor['sheet_path'],donor_sha256=donor['sheet_sha256']);selected.append(r)
 for rr in [r,donor]:
  src=old/'media'/rr['sheet_path'];assert hashlib.sha256(src.read_bytes()).hexdigest()==rr['sheet_sha256']
  dst=P/'media'/rr['sheet_path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
(P/'inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
protocol=json.loads((R/'payload/protocol.json').read_text());protocol.update(stage='exploratory_screen128',ids=ids,donor_rule='next selected group within same split, circular; added dependence disclosed',screen_plan_sha256=hashlib.sha256((R/'screen_plan.json').read_bytes()).hexdigest())
(P/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
worker=(R/'payload/worker.py').read_text().replace("count,8,'elapsed'","count,len(rows)*4,'elapsed'")
(P/'worker.py').write_text(worker)
for arm in ['B1','H-T','H-R']:
 c=json.loads((R/'payload'/f'{arm}.json').read_text());c['output']='/data/rapid_screen_full_v1/outputs/'+arm;(P/f'{arm}.json').write_text(json.dumps(c,indent=2)+'\n')
m={}
for folder in ['accepted_port','adapters']:
 for f in (old/folder).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.'):m[str(f.relative_to(old))]=hashlib.sha256(f.read_bytes()).hexdigest()
for f in P.rglob('*'):
 if f.is_file() and f.name!='manifest.json':m[str(f.relative_to(P))]=hashlib.sha256(f.read_bytes()).hexdigest()
(P/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
rate=.000542+4*.0000131+48*.00000222
budget={'pricing_source':'https://modal.com/pricing','preflight_receipts_seconds':[89.691327408,75.851332676,70.941242139],'preflight_reserved_after_completion_usd':1,'preflight_estimated_resources_usd':sum([89.691327408,75.851332676,70.941242139])*rate,'full_gpu_max_seconds_each':4350,'max_calls':3,'max_gpu_cpu_memory_usd':3*4350*rate,'cpu_orchestrator_reserve_usd':.23,'full_reservation_usd':9.8,'modal_total_reserved':29.1+1+9.8,'overall_total_reserved':89.1+1+9.8,'modal_cap':50,'overall_cap':100,'actual_invoice_known':False,'automatic_retries':0,'forecast_seconds_each_with25percent_margin':{arm:json.loads((checks/arm/'summary.json').read_text())['seconds']*64*1.25+60 for arm in ['B1','H-T','H-R']}}
assert max(budget['forecast_seconds_each_with25percent_margin'].values())<4250
assert budget['overall_total_reserved']<=100
(F/'budget.json').write_text(json.dumps(budget,indent=2)+'\n')
print(json.dumps(budget,indent=2))
