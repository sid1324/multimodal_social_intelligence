"""Descriptive visual-dependence analysis; all registered development items retained."""
from pathlib import Path
import json,hashlib,statistics
S=Path(__file__).resolve().parents[1];O=S/'visual_dependence_v1';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=O/'protocol.json';ids=json.loads(protocol.read_text())['selected_development_ids'];gold=json.loads((O/'development_targets.json').read_text())
out={'scope':'Development-only descriptive sensitivity, no causal or efficacy inference; mismatched/blank labels are original-image labels, not valid counterfactual ground truth','arms':{}}
for arm in ['B1','H-T','H-R']:
 root=S/f'runs/visual_dependence_v1/full/{arm}';sm=json.loads((root/'summary.json').read_text());ident=json.loads((root/'identity.json').read_text());assert sm['n']==32 and sm['status']=='complete' and (root/'COMPLETE').read_text().strip()==sha(root/'summary.json');assert sm['identity_sha256']==sha(root/'identity.json')
 for k,p in [('config_sha256',O/f'{arm}_full.json'),('script_sha256',S/'scripts/run_visual_dependence.py'),('core_sha256',S/'scripts/visual_dependence_core.py'),('protocol_sha256',protocol)]:assert ident[k]==sha(p)
 stats={}
 for cond in ['mismatched','blank']:
  vals=[]
  for i in ids:
   r=json.loads((root/(i+'.json')).read_text());assert r['example_id']==i and r['clean_repeat_exact'];a=r['conditions']['clean']['answer'];b=r['conditions'][cond]['answer'];q=gold[i]['vote_probs'];loss=lambda x:-sum(v*p for v,p in zip(q,x['conditional_log_probabilities']));vals.append({'id':i,'nll_delta':loss(b)-loss(a),'p_impossible_delta':b['conditional_probabilities'][2]-a['conditional_probabilities'][2],'argmax_flip':int(a['argmax']!=b['argmax']),'wrong_recall_delta':int(b['argmax']==0)-int(a['argmax']==0) if gold[i]['unique_mode']==0 else None})
  stats[cond]={'n':32,'mean':{k:statistics.mean(r[k] for r in vals if r[k] is not None) for k in ['nll_delta','p_impossible_delta','argmax_flip','wrong_recall_delta']},'per_item':vals}
 out['arms'][arm]=stats
(O/'analysis.json').write_text(json.dumps(out,indent=2));(O/'analysis_COMPLETE').write_text(sha(O/'analysis.json')+'\n')
print(json.dumps({a:{k:v['mean'] for k,v in b.items()} for a,b in out['arms'].items()}))
