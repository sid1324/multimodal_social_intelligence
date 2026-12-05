"""Admit reviewed development annotations without silently dropping hard cases."""
from pathlib import Path
import json,hashlib,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'evidence_selector_v1'))
from regions import eligible_pixels

def validate(proposals, reference, require_independent=True):
 ref={r['id']:r for r in reference};seen=set();counts={}
 if len(ref)!=len(reference):raise ValueError('Duplicate frozen reference ID')
 if len(proposals)!=len(ref):raise ValueError('Full frozen packet required, including unsuitable cases')
 for r in proposals:
  i=r['id']
  if i in seen or i not in ref:raise ValueError('Duplicate/unknown ID')
  seen.add(i);base=ref[i]
  for k in ['group_id','question_sha256','image_sha256']:
   if r[k]!=base[k]:raise ValueError('Identity drift: '+k)
  if not r.get('reviewer') or not r.get('reviewer_type'):raise ValueError('Missing reviewer provenance')
  if r.get('status')!='reviewed':raise ValueError('Every case requires completed review, including unsuitable cases')
  if r['reviewer_type'] not in ['independent_human','assistant']:raise ValueError('Unknown reviewer provenance')
  if require_independent and r['reviewer_type']!='independent_human':raise ValueError('Independent review required; model proposals remain exploratory')
  if r.get('suitability') not in ['usable','uncertain','not_visually_answerable']:raise ValueError('Explicit suitability required')
  if not r.get('evidence_rationale'):raise ValueError('Review rationale required')
  for k in ['text_alone_sufficient','requires_unavailable_audio','subtitles_confound']:
   if type(r.get(k)) is not bool and r.get(k)!='uncertain':raise ValueError('Explicit modality audit required: '+k)
  if r['suitability']=='usable':
   mask=eligible_pixels((512,1024),r,base['question_sha256'],base['image_sha256'])
   if not mask.any():raise ValueError('No reviewed irrelevant pixels: cannot run preservation intervention')
   counts[i]={'eligible_pixels':int(mask.sum()),'suitability':'usable'}
  else:counts[i]={'eligible_pixels':0,'suitability':r['suitability'],'reason':r['evidence_rationale']}
 return {'complete':True,'independent_review':require_independent,'items':counts,'n_total':len(ref),'n_usable':sum(v['suitability']=='usable' for v in counts.values()),'exclusions_policy':'All unsuitable cases retained and counted; freeze run IDs before model outcomes; no replacing unfavorable outcomes'}

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('review',type=Path);ap.add_argument('--exploratory-model-review',action='store_true');a=ap.parse_args()
 load=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
 result=validate(load(a.review),load(P/'E1_review_packet.jsonl'),not a.exploratory_model_review)
 result['review_sha256']=hashlib.sha256(a.review.read_bytes()).hexdigest()
 print(json.dumps(result,indent=2))
