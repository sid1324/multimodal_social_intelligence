import json, hashlib, shutil
from pathlib import Path
R=Path(__file__).resolve().parent; P=R/'payload'; old=R.parent/'completion_control_v1/payload'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d): p.write_text(json.dumps(d,indent=2)+'\n')
rows=[json.loads(x) for x in (old/'inputs.jsonl').read_text().splitlines()]
groups=sorted({r['group_id'] for r in rows},key=lambda x:hashlib.sha256(('rapid-v1:'+x).encode()).hexdigest())
A=set(groups[::2]); B=set(groups[1::2]); assert not A&B
# All exposed items retained in the screening split; no invented fresh confirmation set.
split={'A':[r['id'] for r in rows if r['group_id'] in A],'B':[r['id'] for r in rows if r['group_id'] in B]}
save(R/'splits.json',{'status':'exploratory_exposed','groups_A':sorted(A),'groups_B':sorted(B),**split})
byid={r['id']:r for r in rows}; selected=[next(r for r in rows if r['group_id']==g) for g in groups[:2]]
for r in selected:
 donor=next(x for x in rows if x['group_id']!=r['group_id']); r['donor_id']=donor['id']; r['donor_sheet_path']=donor['sheet_path']; r['donor_sha256']=donor['sheet_sha256']
 for rel,digest in [(r['sheet_path'],r['sheet_sha256']),(donor['sheet_path'],donor['sheet_sha256'])]:
  src=old/'media'/rel; assert sha(src)==digest
  dst=P/'media'/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dst)
(P/'inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
protocol={'stage':'technical_preflight_only','ids':[r['id'] for r in selected],'arms':['B1','H-T','H-R'],'conditions':['clean','mismatch','blank','text'],'endpoint':'joint action justification accuracy; sensible-set IoU remains separate','scoring':'five integer completions plus native terminator, mean token logprob, conditional normalization for pair selection','joint':'all five action-conditioned justification prompts; no gold conditioning','outcome_access':'none at preflight','parity':'cached visual features vs direct pixel reference on first clean prompt; repeat scores','tolerance_max_abs_logprob':0.001,'screen_selection':'source-group hash, no outcome selection','confirmatory_holdout':None}
save(P/'protocol.json',protocol)
for arm in protocol['arms']:
 c=json.loads((old/(arm+'.json')).read_text()); c['output']='/data/rapid_screen_v1/preflight/'+arm;save(P/(arm+'.json'),c)
# Existing immutable source/adapter trees are mounted from original payload by launcher.
save(R/'authorization.json',{'modal_cap_usd':50,'overall_cap_usd':100,'user_message':'increase your budget to fifty dollars','prior_conservative_modal_reservations':29.1,'preflight_new_reservation_usd':3,'overall_prior_conservative_reservations':89.1,'overall_with_preflight':92.1,'actual_invoice_known':False,'no_new_instances':True})
save(R/'preparation_receipt.json',{'ids':protocol['ids'],'input_sha256':sha(P/'inputs.jsonl'),'split_sha256':sha(R/'splits.json'),'protocol_sha256':sha(P/'protocol.json'),'media_verified':True})
