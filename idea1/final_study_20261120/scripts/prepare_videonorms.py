"""Build source-disjoint manifests without using model predictions.

Native binary adherence task; annotations with different norm texts remain
different units. Files are preparation artifacts, not authorization to train.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
LABELS={'Adherence':0,'遵守':0,'Violation':1,'违反':1}
OUT=ROOT/'data/prepared'
OUT.mkdir(exist_ok=True)

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()
def normalize(value):
    return ' '.join(unicodedata.normalize('NFC',value).split())
def write_rows(name,rows):
    (OUT/name).write_text(''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in rows))

benchmark=json.loads((ROOT/'data/benchmark.json').read_text())
with (ROOT/'data/full_annotations.csv').open(encoding='utf-8-sig') as stream:
    raw=list(csv.DictReader(stream))
audit=json.loads((ROOT/'audit/annotation_groups.json').read_text())
parent={}
def find(x):
    parent.setdefault(x,x)
    if parent[x]!=x:
        parent[x]=find(parent[x])
    return parent[x]
def union(a,b):
    a,b=find(a),find(b)
    parent[max(a,b)]=min(a,b)
for directory,sources in audit['parent_to_sources'].items():
    for source in sources:
        union('dir:'+directory,'yt:'+source)
# Visual review: shared narrative scene; the clip4 directory currently has no
# annotations, but union it explicitly so later imports cannot split that scene.
union('dir:ipartment_clips_all/ipartment_video1_clip3',
      'dir:ipartment_clips_all/ipartment_video1_clip4')
def group(row):
    directory=str(Path(row['video_file']).parent)
    if directory not in audit['parent_to_sources']:
        raise ValueError(f'Unmapped annotation directory: {directory}')
    return find('dir:'+directory)

group_languages=defaultdict(set)
for row in benchmark+raw:
    group_languages[group(row)].add(row['language'])
if any(len(v)!=1 for v in group_languages.values()):
    raise ValueError('Cross-language source component needs explicit split handling')
assignments={}
for language in sorted({r['language'] for r in benchmark}):
    keys=sorted([g for g,langs in group_languages.items() if langs=={language}],
                key=lambda g:digest('videonorms_split_v1|20261120|'+g))
    n_test=max(1,round(.2*len(keys))); n_dev=max(1,round(.2*len(keys)))
    for i,key in enumerate(keys):
        assignments[key]='test' if i<n_test else 'dev' if i<n_test+n_dev else 'train'

grouped=defaultdict(list); excluded=[]
for index,row in enumerate(raw):
    norm=normalize(row['specific_norm'])
    if row['norm_adherence'] not in LABELS or not norm or norm in ('N/A','None','无','無'):
        excluded.append({'csv_row':index+2,'item_id':row['item_id'],
                         'reason':'missing_or_invalid_label_or_norm'})
        continue
    grouped[(row['item_id'],norm)].append(row)
units=[]
for (item,norm),votes in sorted(grouped.items()):
    for field in ('video_file','transcript','language','culture'):
        if len({r[field] for r in votes})!=1:
            raise ValueError(f'Inconsistent {field} within unit {item}')
    annotators=[r['annotator_index'] for r in votes]
    if len(set(annotators))!=len(annotators):
        raise ValueError(f'Duplicate annotator within unit {item}')
    row=votes[0]; counts=Counter(LABELS[r['norm_adherence']] for r in votes)
    units.append({'id':digest(item+'|'+norm),'item_id':item,'group_id':group(row),
                  'split':assignments[group(row)],'video_file':row['video_file'],
                  'input':{k:row[k] for k in ('language','culture','transcript')},
                  'specific_norm':norm,'vote_probs':[counts[0]/len(votes),counts[1]/len(votes)],
                  'num_votes':len(votes),'annotator_indices':annotators})
bench=[]
for row in benchmark:
    bench.append({'id':row['item_id'],'group_id':group(row),'split':assignments[group(row)],
                  'video_file':row['video_file'],
                  'input':{k:row[k] for k in ('language','culture','transcript')},
                  'specific_norm':normalize(row['specific_norm']),
                  'label':LABELS[row['norm_adherence']]})
for split in ('train','dev','test'):
    write_rows('full_'+split+'.jsonl',[r for r in units if r['split']==split])
    write_rows('benchmark_'+split+'.jsonl',[r for r in bench if r['split']==split])
train_clips={r['video_file'] for r in units if r['split']=='train'}
test_clips={r['video_file'] for r in bench if r['split']=='test'}
assert not train_clips & test_clips
components=[]
for key,split in sorted(assignments.items()):
    bs=[r for r in bench if r['group_id']==key]
    fs=[r for r in units if r['group_id']==key]
    components.append({'group_id':key,'split':split,'language':next(iter(group_languages[key])),
                       'benchmark_rows':len(bs),'full_units':len(fs),
                       'benchmark_label_counts':dict(Counter(r['label'] for r in bs))})
report={'status':'prepared; prospective training protocol not yet frozen',
        'split_rule':'hash-rank source components within language; first round(20%) test, next round(20%) dev, rest train; no outcome optimization',
        'split_seed':20261120,'label_order':['adherence','violation'],
        'normalization':'Unicode NFC and whitespace only; no paraphrase/translation merging',
        'aggregation':'soft vote fractions within item and identical normalized norm; ties retained',
        'excluded_annotation_rows':excluded,'full_units':len(units),'components':components,
        'counts':{split:{'benchmark_rows':sum(r['split']==split for r in bench),
                         'full_units':sum(r['split']==split for r in units),
                         'groups':sum(r['split']==split for r in components)} for split in ('train','dev','test')},
        'manifest_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.jsonl'))}}
(ROOT/'audit/prepared_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps({'counts':report['counts'],'excluded_rows':len(excluded),'full_units':len(units)},indent=2))
