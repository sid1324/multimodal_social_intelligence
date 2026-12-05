"""Admit only complete, identity-bound matched temporal diagnostics."""
import hashlib,json,math
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def require(ok,message):
 if not ok:raise ValueError(message)

def admit(root):
 root=Path(root);protocol=load(root/'protocol.json');payload=root/'payload'
 require(sha(root/'inputs.jsonl')==protocol['inputs_sha256'],'Input manifest changed')
 rows=[json.loads(l) for l in (root/'inputs.jsonl').read_text().splitlines()]
 ids=protocol['ids'];conditions=protocol['conditions'];arms=protocol['arms']
 require([r['id'] for r in rows]==ids and len(ids)==len(set(ids))==32,'Cohort identity changed')
 require(len({r['group_id'] for r in rows})==32,'Source groups not unique')
 require(arms==['B1','H-T','H-R'] and conditions==['uniform8','oracle_event','random_window'],'Comparison family changed')
 pins=load(payload/'accepted_port/configs/runtime_pins.json');admitted={};hardware=None
 for arm in arms:
  d=root/'results'/arm;summary=load(d/'summary.json');identity=load(d/'identity.json');config=load(payload/(arm+'.json'))
  require(summary['status']=='complete' and summary['n']==96 and summary['arm']==arm,'Incomplete or wrong arm')
  require((d/'COMPLETE').read_text().strip()==sha(d/'summary.json'),'Completion hash mismatch')
  require(identity['config_sha256']==sha(payload/(arm+'.json')),'Config mismatch')
  require(identity['protocol_sha256']==sha(root/'protocol.json'),'Protocol mismatch')
  require(identity['source']==pins['transformers']['modeling_qwen3_5_sha256'],'Scientific source mismatch')
  export=payload/'adapters'/arm/'export_report.json'
  require(identity['export_sha256']==sha(export)==config['export_sha256'],'Export mismatch')
  require(identity['training']==load(export)['identity'],'Training lineage mismatch')
  require(identity['training']['arm']==arm and identity['training']['seed']=='17','Wrong checkpoint arm or seed')
  require(identity.get('oracle_diagnostic') is True,'Missing oracle disclosure')
  h=identity['hardware'];require(h['name']=='NVIDIA L40S' and bool(h['driver']),'Unexpected or missing hardware')
  if hardware is None:hardware=h
  require(h==hardware,'Mixed hardware/driver tiers')
  expected={hashlib.sha256((i+'|'+c).encode()).hexdigest()+'.json' for i in ids for c in conditions}
  actual={f.name for f in d.glob('*.json') if len(f.stem)==64}
  require(actual==expected,'Missing or extra outcome records')
  arm_rows=[]
  for row in rows:
   for condition in conditions:
    name=hashlib.sha256((row['id']+'|'+condition).encode()).hexdigest()+'.json';r=load(d/name)
    require(r['id']==row['id'] and r['group_id']==row['group_id'] and r['condition']==condition,'Outcome identity mismatch')
    require(r['identity_sha256']==sha(d/'identity.json'),'Unbound outcome identity')
    require(r['sheet_sha256']==row['views'][condition]['sha256'],'Wrong image view')
    require(r['prompt_sha256']==row['native_reference']['prompt_sha256'],'Prompt mismatch')
    lp=r['log_probs'];require(len(lp)==2 and all(math.isfinite(x) for x in lp),'Invalid probabilities')
    m=max(lp);require(abs(m+math.log(sum(math.exp(x-m) for x in lp)))<1e-6,'Unnormalized probabilities')
    require(math.isfinite(r['log_answer_mass']) and r['log_answer_mass']<=1e-6,'Invalid answer mass')
    arm_rows.append(r)
  admitted[arm]=arm_rows
 return admitted
