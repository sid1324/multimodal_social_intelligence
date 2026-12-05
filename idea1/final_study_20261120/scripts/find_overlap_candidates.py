"""Find cross-source visual similarities for manual review, not automatic leakage verdicts."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
records=json.loads((ROOT/'audit/frame_manifest.json').read_text())
groups=json.loads((ROOT/'audit/annotation_groups.json').read_text())
parent={}
def find(x):
    parent.setdefault(x,x)
    if parent[x]!=x:
        parent[x]=find(parent[x])
    return parent[x]
def union(a,b):
    a,b=find(a),find(b)
    parent[max(a,b)]=min(a,b)
for directory,sources in groups['parent_to_sources'].items():
    for source in sources:
        union('dir:'+directory,'yt:'+source)
def source_group(record):
    # Archive prefix US_Videos/ or Chinese_Videos/ is not in annotation paths.
    relative=Path(record['clip_path'])
    directory=str(Path(*relative.parts[1:]).parent)
    return find('dir:'+directory)

hashes=np.array([[int(h,16) for h in r['frame_dhashes']] for r in records],dtype=np.uint64)
contrast=np.array([r['frame_contrast'] for r in records])
candidates=[]
for i in range(len(records)):
    for j in range(i+1,len(records)):
        if source_group(records[i])==source_group(records[j]):
            continue
        distances=np.bitwise_count(hashes[i,:,None]^hashes[j,None,:])
        close=(distances<=4)&(contrast[i,:,None]>15)&(contrast[j,None,:]>15)
        # At least two sampled frames from each clip; inspect visually before merging.
        if close.any(axis=0).sum()>=2 and close.any(axis=1).sum()>=2:
            candidates.append({'clip_a':records[i]['clip_path'],'clip_b':records[j]['clip_path'],
                               'sheet_a':records[i]['sheet_path'],'sheet_b':records[j]['sheet_path'],
                               'minimum_hamming_distance':int(distances.min()),
                               'matched_frame_pairs':np.argwhere(close).tolist()})
report={'rule':'dHash <=4 on >=2 frames in each clip, grayscale contrast >15; manual-review candidates only',
        'source_components':len({find('yt:'+g['source_id']) for g in groups['source_groups']}),
        'candidates':candidates,'candidate_count':len(candidates),
        'limitation':'Sparse-frame similarity screening cannot guarantee absence of overlapping footage.',
        'clip_source_groups':{r['clip_path']:source_group(r) for r in records}}
(ROOT/'audit/visual_overlap_candidates.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'source_components':report['source_components'],'candidate_count':len(candidates)}))
