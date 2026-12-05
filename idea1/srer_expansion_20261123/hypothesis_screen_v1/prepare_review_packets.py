"""Outcome-blind development review packets, not accepted evidence annotations."""
from pathlib import Path
import json,hashlib,collections,csv,re,unicodedata
P=Path(__file__).resolve().parent;W=P.parents[1];D=W/'final_study_20261120/data'
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(D/'prepared/full_dev.jsonl'); train=read(D/'prepared/full_train.jsonl')
assert not {r['group_id'] for r in rows}&{r['group_id'] for r in train}
frames=json.loads((W/'final_study_20261120/audit/frame_manifest.json').read_text())
frame_index={f['clip_path']:f for f in frames}
def frame(r):
 matches=[f for k,f in frame_index.items() if k==r['video_file'] or k.endswith('/'+r['video_file'])]
 assert len(matches)==1
 f=matches[0];p=W/'final_study_20261120'/f['sheet_path'];assert p.is_file() and sha(p)==f['sheet_sha256']
 return {'image_path':str(p),'image_sha256':f['sheet_sha256'],'frame_times_seconds':f['frame_times_seconds']}
bygroup=collections.defaultdict(list)
for r in sorted(rows,key=lambda r:h('E1-v1:'+r['id'])):bygroup[r['group_id']].append(r)
chosen=[];used=set()
while len(chosen)<32:
 progress=False
 for g in sorted(bygroup,key=h):
  while bygroup[g] and bygroup[g][0]['video_file'] in used:bygroup[g].pop(0)
  if bygroup[g] and len(chosen)<32:
   r=bygroup[g].pop(0);chosen.append(r);used.add(r['video_file']);progress=True
 assert progress

def packet(r):
 question=[r['specific_norm'],r['input']['transcript'],r['input']['culture']]
 return {'id':r['id'],'group_id':r['group_id'],'split':'dev','question':r['specific_norm'],'transcript':r['input']['transcript'],'culture':r['input']['culture'],'question_sha256':hashlib.sha256(json.dumps(question,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),**frame(r),'status':'unreviewed','reviewer':None,'evidence_rationale':None,'relevant':[],'uncertain':[],'irrelevant':[],'text_alone_sufficient':None,'requires_unavailable_audio':None,'subtitles_confound':None}
(P/'E1_review_packet.jsonl').write_text(''.join(json.dumps(packet(r),ensure_ascii=False)+'\n' for r in chosen))
clips=collections.defaultdict(list)
for r in rows:clips[r['video_file']].append(r)
pairs=[]
for clip,rs in sorted(clips.items(),key=lambda kv:h('E2-v1:'+kv[0])):
 rs=sorted(rs,key=lambda r:h(r['id']))
 if len({r['specific_norm'] for r in rs})<2:continue
 r1=rs[0];r2=next(r for r in rs[1:] if r['specific_norm']!=r1['specific_norm'])
 pairs.append({'scene':clip,'questions':[packet(r1),packet(r2)],'different_required_evidence_reviewed':False,'review_status':'unreviewed; different wording does not establish different evidence'})
 if len(pairs)==16:break
assert len(pairs)==16
(P/'E2_pair_review_packet.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pairs))
# Official prose kept separate from blinded visual review, to avoid copying answers into masks.
norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s or '')).strip()
with (D/'full_annotations.csv').open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
lookup=collections.defaultdict(list)
for r in raw:lookup[(r['item_id'],norm(r['specific_norm']))].append(r)
selected={r['id']:r for r in chosen}
for p in pairs:
 for q in p['questions']:selected[q['id']]=next(r for r in rows if r['id']==q['id'])
prose=[]
for i,r in selected.items():
 votes=[v for v in lookup[(r['item_id'],norm(r['specific_norm']))] if v['annotator_index'] in r['annotator_indices']]
 assert len(votes)==r['num_votes']
 prose.append({'id':i,'annotations':[{k:v[k] for k in ['annotator_index','verbal_evidence','nonverbal_evidence','timestamp_start','timestamp_end']} for v in votes],'use':'Separate annotation audit only; may reveal outcome; forbidden inference input'})
(P/'official_evidence_review_only.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in prose))
report={'status':'Packets prepared, not reviewed; no mask or training launch authorized by this receipt','E1_n':32,'E1_sources':dict(collections.Counter(r['group_id'] for r in chosen)),'E2_scenes':16,'E2_sources':len({p['questions'][0]['group_id'] for p in pairs}),'all_dev_sources':7,'training_sources':18,'dev_train_group_overlap':0,'selection':'Stable hash, no model outcomes or gold vote probabilities used','exposure':'Development benchmark previously exposed; appropriate for exploratory screening, not fresh confirmation','files':{f.name:sha(f) for f in P.glob('*packet.jsonl')}}
(P/'review_preparation_COMPLETE.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
