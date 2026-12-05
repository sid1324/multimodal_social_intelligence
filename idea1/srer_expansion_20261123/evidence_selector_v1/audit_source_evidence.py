"""Audit original evidence metadata; keep supervision out of inference inputs."""
import csv,json,hashlib,re,collections,unicodedata
from pathlib import Path
P=Path(__file__).resolve().parent;W=P.parents[1];D=W/'final_study_20261120/data'
read=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
normalize=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s or '')).strip()
with (D/'full_annotations.csv').open(encoding='utf-8-sig') as f:
 reader=csv.DictReader(f);fields=reader.fieldnames;raw=list(reader)
bench=json.loads((D/'benchmark.json').read_text())
frames=json.loads((W/'final_study_20261120/audit/frame_manifest.json').read_text())
# Field-key audit does not reinterpret natural language evidence as boxes.
region_fields=[k for k in fields if any(t in k.lower() for t in ('bbox','bounding','polygon','segmentation'))]
assert not region_fields
training=read(D/'prepared/full_train.jsonl');lookup={}
for r in raw:lookup.setdefault((r['item_id'],normalize(r['specific_norm'])),[]).append(r)
out=[];unmatched=[]
for r in training:
 votes=[x for x in lookup.get((r['item_id'],normalize(r['specific_norm'])),[]) if x['annotator_index'] in r['annotator_indices']]
 if len(votes)!=r['num_votes']:unmatched.append(r['id']);continue
 out.append({'id':r['id'],'item_id':r['item_id'],'group_id':r['group_id'],'split':'train','video_file':r['video_file'],'input':r['input'],'specific_norm':r['specific_norm'],'annotations':[{'annotator_index':x['annotator_index'],'verbal_evidence':x['verbal_evidence'],'nonverbal_evidence':x['nonverbal_evidence'],'timestamp_start':x['timestamp_start'],'timestamp_end':x['timestamp_end']} for x in votes],'use':'Training supervision only; annotation prose may reveal target answer. Never append to evaluation prompt.'})
assert not unmatched,unmatched[:5]
(P/'training_evidence_supervision.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
def seconds(value):
 parts=str(value).strip().split(':')
 if len(parts) not in (2,3):raise ValueError(value)
 result=0.
 for x in parts:result=result*60+float(x)
 return result
coverage=[]
for r in bench:
 fs=[x for x in frames if x['clip_path'].endswith('/'+r['video_file'])]
 assert len(fs)==1
 f=fs[0];result={'id':r['item_id'],'interval_assumption':'timestamps are clip-relative; requires documentation confirmation','duration':f['duration_seconds']}
 try:
  start,end=seconds(r['timestamp_start']),seconds(r['timestamp_end'])
  if not 0<=start<=end<=f['duration_seconds']+.1:raise ValueError('outside clip')
  result.update(valid_interval=True,start=start,end=end,num_sampled_frames_inside=sum(start<=x<=end for x in f['frame_times_seconds']))
 except ValueError:result.update(valid_interval=False,raw_interval=[r['timestamp_start'],r['timestamp_end']])
 coverage.append(result)
(P/'temporal_coverage_diagnostic.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in coverage))
# Flags are screening, NOT validated modality annotation.
audio=re.compile(r'\b(tone|voice|intonation|prosody|pitch|audible|loud|laugh|laughing)\b|语气|语调|声音|声调|音量|口气',re.I)
visual=re.compile(r'\b(gaze|gesture|smile|smiling|facial|eye contact|posture|nod|nodding|expression|body language)\b|眼神|表情|微笑|姿态|动作|点头|肢体',re.I)
counts=collections.Counter()
for r in raw:
 text=r['nonverbal_evidence'];counts['nonempty_nonverbal']+=bool(text.strip());counts['audio_keyword_flag']+=bool(audio.search(text));counts['visual_keyword_flag']+=bool(visual.search(text));counts['both_keyword_flags']+=bool(audio.search(text) and visual.search(text))
valid=[r for r in coverage if r['valid_interval']]
receipt={'source_files':{str(f.relative_to(W)):sha(f) for f in (D/'full_annotations.csv',D/'benchmark.json',D/'prepared/full_train.jsonl')},'raw_rows':len(raw),'benchmark_rows':len(bench),'fields':fields,'spatial_box_fields':region_fields,'training_units_prepared':len(out),'training_votes':sum(len(r['annotations']) for r in out),'modality_keyword_screen_not_ground_truth':dict(counts),'temporal_coverage_assuming_clip_relative':{'valid_intervals':len(valid),'invalid_or_outside_clip':len(coverage)-len(valid),'zero_frames_inside':sum(r['num_sampled_frames_inside']==0 for r in valid),'one_frame_inside':sum(r['num_sampled_frames_inside']==1 for r in valid)},'limits':['Evidence text is not spatial annotation and may reveal the label.','Audio keywords do not demonstrate audio necessity; human review required.','No sampled frame within annotated interval does not establish failure to recognize the norm.','Existing source-group splits reused; all542 benchmark outcomes previously exposed; revised-method confirmation needs independent holdout.','No model outcomes used in this preparation; no compute launched.']}
(P/'source_evidence_audit.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
