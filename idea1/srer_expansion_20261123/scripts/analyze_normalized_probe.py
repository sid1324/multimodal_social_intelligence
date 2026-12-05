"""Descriptive frozen development diagnostic; retains every registered item."""
from pathlib import Path
import hashlib,json,tarfile,statistics
S=Path(__file__).resolve().parents[1]; O=S/'normalized_probe_v1'
sha=lambda b:hashlib.sha256(b).hexdigest()
a=O/'results.tar.gz'; assert sha(a.read_bytes())=='95e82f2188404a78e42f365ca061dbae053ecfb3cb7ec8d7f38c795192e948e3'
protocol=O/'protocol.json'; ids=json.loads(protocol.read_text())['selected_development_ids']
gold={r['example_id']:r for r in map(json.loads,(S.parent/'multimodal_social_intelligence/grounded_norm_sft/private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()) if r['split']=='dev'}
out={'scope':'Exploratory development-only descriptive diagnostics, all32 retained; not revised training efficacy or confirmatory inference','archive_sha256':sha(a.read_bytes()),'arms':{}}
with tarfile.open(a) as t:
 def get(n):return t.extractfile(n).read()
 for arm in ['B1','H-T','H-R']:
  root=f'runs/normalized_probe_v1/full/{arm}/'; sm=json.loads(get(root+'summary.json')); identity=json.loads(get(root+'identity.json'))
  assert sm['status']=='complete' and sm['n']==32 and get(root+'COMPLETE').decode().strip()==sha(get(root+'summary.json'))
  assert sm['identity_sha256']==sha(get(root+'identity.json'))
  for k,p in [('config_sha256',O/f'{arm}_full.json'),('core_sha256',S/'scripts/normalized_strength_probe_core.py'),('script_sha256',S/'scripts/run_normalized_probe.py'),('protocol_sha256',protocol)]:assert identity[k]==sha(p.read_bytes())
  rows=[json.loads(get(root+i+'.json')) for i in ids]; assert [r['example_id'] for r in rows]==ids
  stats={}
  for fam in ['FA','D']:
   vals={k:[] for k in ['targeted','original_random','normalized_targeted','normalized_random']}; unmatched=[]
   for r in rows:
    f=r['families'][fam]; assert f['parity']['max_logprob_difference']<=1e-6 and f['parity']['relative_output']<=1e-5
    assert f['within_caliper']==all(e<=.1 for e in f['relative_errors'])
    if not f['within_caliper']:unmatched.append({'id':r['example_id'],'errors':f['relative_errors']})
    q=gold[r['example_id']]['vote_probs']; mode=gold[r['example_id']]['unique_mode']; clean=r['clean']
    loss=lambda x:-sum(p*l for p,l in zip(q,x['conditional_log_probabilities']))
    for label in vals:
     v=f['grid'][label]; vals[label].append({'nll_delta':loss(v)-loss(clean),'p_impossible_delta':v['conditional_probabilities'][2]-clean['conditional_probabilities'][2],'wrong_recall_delta':int(v['argmax']==0)-int(clean['argmax']==0) if mode==0 else None})
   means={k:{m:statistics.mean(x[m] for x in rs if x[m] is not None) for m in rs[0]} for k,rs in vals.items()}
   stats[fam]={'n':32,'matched':32-len(unmatched),'unmatched':unmatched,'means_perturbed_minus_clean':means,'normalized_target_minus_random':{k:means['normalized_targeted'][k]-means['normalized_random'][k] for k in means['normalized_targeted']},'interpretation':'Descriptive only; Delta matching incomplete' if unmatched else 'Matching achieved; development response is not held-out efficacy'}
  out['arms'][arm]=stats
(O/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
