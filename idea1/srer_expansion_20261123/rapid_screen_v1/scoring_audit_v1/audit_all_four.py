import json,sys,runpy,math,copy
from pathlib import Path
from collections import Counter
F=Path(__file__).resolve().parent; R=F.parent
sys.path.insert(0,str(R))
from scoring import recipe,normalize
sys.argv=['analyze.py','--cache',str(R/'screen_b_full_v1/download/outputs')]
x=runpy.run_path(str(R/'screen_b_full_v1/analyze.py'));cache=x['cache'];gold=x['gold'];ids=x['freeze']['full_ids']
for folder,arm in [('targeted_full_b_v1','H-T'),('mixed_full_b_v1_attempt2','MIXED')]:
 receipt=json.loads((R/folder/'analysis_exit.json').read_text())
 assert receipt['exit_code']==0, 'Requires complete admitted arm'
 root=R/folder/'download/outputs'
 if not root.exists():root=R/folder/'download'
 sys.argv=['analyze.py','--cache',str(root)]
 admitted=runpy.run_path(str(R/folder/'analyze.py'))
 assert set(admitted['new'])==set(ids)
 for i,r in admitted['new'].items():cache[i,arm]=r
out={'n':len(ids),'scope':'post-screen descriptive scoring audit; no retuning','arms':{}}
for arm in ['B1','H-T','H-R','MIXED']:
 d={}
 for mode in ['mean','sum']:
  recs=[]
  for i in ids:
   r=copy.deepcopy(cache[i,arm])
   if mode=='sum':
    for row in r['scores']:row['mean_logprobs']=row['sum_logprobs']
   recs.append(r)
  seq=[recipe([r]) for r in recs];joint=[recipe([r],joint=True) for r in recs]
  probs=[[math.exp(v) for v in normalize(r['scores'][0]['mean_logprobs'])] for r in recs]
  conf=[max(p) for p in probs]; correct=[p[0]==gold[i]['correct_idx'] for p,i in zip(seq,ids)]
  ece=0
  for b in range(10):
   indexes=[j for j,c in enumerate(conf) if b/10<=c<(b+1)/10 or b==9 and c==1]
   if indexes:ece+=len(indexes)/len(ids)*abs(sum(conf[j] for j in indexes)/len(indexes)-sum(correct[j] for j in indexes)/len(indexes))
  d[mode]={'sequential_joint_accuracy':sum(p==(gold[i]['correct_idx'],)*2 for p,i in zip(seq,ids))/len(ids),'joint_selection_accuracy':sum(p==(gold[i]['correct_idx'],)*2 for p,i in zip(joint,ids))/len(ids),'action_position_counts':dict(Counter(p[0]+1 for p in seq)),'mean_action_confidence':sum(conf)/len(ids),'action_accuracy':sum(correct)/len(ids),'action_ece_10bins':ece,'mean_action_entropy':sum(-sum(p*math.log(p) for p in ps if p>0) for ps in probs)/len(ids),'mean_action_brier':sum(sum((p-float(k==gold[i]['correct_idx']))**2 for k,p in enumerate(ps)) for ps,i in zip(probs,ids))/len(ids)}
 d['candidate_length_patterns']=dict(Counter(str(r['lengths']) for i in ids for r in cache[i,arm]['scores']))
 out['arms'][arm]=d
out['gold_position_counts']=dict(Counter(gold[i]['correct_idx']+1 for i in ids))
(F/'all_four_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
