from pathlib import Path
import hashlib,json,tarfile,statistics,sys
from strength_matched_probe_core import candidate_supports,choose_match
S=Path(__file__).resolve().parents[1];W=S.parent;O=S/'strength_probe_v1';sha=lambda b:hashlib.sha256(b).hexdigest();a=O/'results.tar.gz';assert sha(a.read_bytes())=='340842c88df0bfe605ae11751a88bb56f3a1a8de9e424d785f4cae367fa93161'
protocol=S/'reviews/reassessment/strength_matched_probe_protocol.json';ids=json.loads(protocol.read_text())['selected_development_ids'];gold={r['example_id']:r for r in map(json.loads,(W/'multimodal_social_intelligence/grounded_norm_sft/private/prepare_normlens_v1/normlens_examples.jsonl').read_text().splitlines()) if r['split']=='dev'};assert set(ids)<=set(gold);out={'scope':'Descriptive development mechanism diagnostic; no held-out efficacy claims','arms':{}}
with tarfile.open(a) as t:
 def get(p):return t.extractfile(p).read()
 for arm in ['B1','H-T','H-R']:
  root=f'srer_expansion_20261123/runs/strength_probe_v1/full/{arm}/';summary=json.loads(get(root+'summary.json'));identity=json.loads(get(root+'identity.json'));cfg=O/f'{arm}_full.json'
  assert summary['n']==32 and summary['status']=='complete' and get(root+'COMPLETE').decode().strip()==sha(get(root+'summary.json'));assert summary['identity_sha256']==sha(get(root+'identity.json'));assert identity['config_sha256']==sha(cfg.read_bytes());assert identity['core_sha256']==sha((S/'scripts/strength_matched_probe_core.py').read_bytes());assert identity['script_sha256']==sha((S/'scripts/run_strength_probe.py').read_bytes());assert identity['protocol_sha256']==sha(protocol.read_bytes())
  data=[json.loads(get(root+i+'.json')) for i in ids];assert [r['example_id'] for r in data]==ids
  inp={r['id']:r for r in json.loads((O/f'{arm}_full_inputs.json').read_text())};stats={}
  for family in ['FA','D']:
   vals={k:[] for k in ['targeted','original_random','strength_matched_random']};unmatched=[];paritymax=0
   for row in data:
    i=row['example_id'];f=row['families'][family];grid=f['grid'];support=json.loads((W/inp[i]['cache_path']).read_text())['payload']['support'];expected=candidate_supports(i,family,len(support['patches']),len(support['targeted']))
    for j,v in enumerate(expected):assert grid[f'candidate_{j}']['support']==v
    strengths=[grid[f'candidate_{j}']['match_strength'] for j in range(8)];match=choose_match(grid['targeted']['match_strength'],strengths);assert match==f['match'];paritymax=max(paritymax,f['parity']['max_logprob_difference']);assert f['parity']['max_logprob_difference']<=1e-6 and f['parity']['relative_output']<=1e-5
    if not match['within_caliper']:unmatched.append(i)
    q=gold[i]['vote_probs'];mode=gold[i]['unique_mode'];clean=row['clean'];cleanloss=-sum(x*y for x,y in zip(q,clean['conditional_log_probabilities']))
    for label in vals:
     g=grid['candidate_'+str(match['candidate_index'])] if label=='strength_matched_random' else grid[label];r=g['answer'];loss=-sum(x*y for x,y in zip(q,r['conditional_log_probabilities']));vals[label].append({'id':i,'nll_delta':loss-cleanloss,'p_impossible_delta':r['conditional_probabilities'][2]-clean['conditional_probabilities'][2],'wrong_recall_delta':(int(r['argmax']==0)-int(clean['argmax']==0)) if mode==0 else None,'strength':g['match_strength']})
   means={}
   for label,rs in vals.items():
    means[label]={k:statistics.mean(r[k] for r in rs if r[k] is not None) for k in ['nll_delta','p_impossible_delta','wrong_recall_delta','strength']}
   stats[family]={'n':32,'matched_within_caliper':32-len(unmatched),'unmatched_ids':unmatched,'matched_contrast_status':'all matched' if not unmatched else 'inconclusive matching; closest-candidate means descriptive only, no exclusions','conditions_all32':means,'native_parity_max_logprob_difference':paritymax}
  out['arms'][arm]=stats
(O/'analysis.json').write_text(json.dumps(out,indent=2));(O/'backup_COMPLETE.json').write_text(json.dumps({'archive_sha256':sha(a.read_bytes()),'all96_records_verified':True,'protocol_and_matching_recomputed':True},indent=2));print(json.dumps(out,indent=2))
