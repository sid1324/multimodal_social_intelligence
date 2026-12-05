"""Check annotation-relative time windows against actual media durations."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'data/benchmark.json').read_text())
media=json.loads((ROOT/'audit/media_integrity.json').read_text())
frames={r['clip_path']:r for r in json.loads((ROOT/'audit/frame_manifest.json').read_text())}

def seconds(value):
    fields=str(value).strip().split(':')
    if len(fields) not in (2,3):
        raise ValueError('Expected m:s or h:m:s')
    result=0.
    for f in fields:
        result=result*60+float(f)
    return result

results=[]
for row in rows:
    frame=frames[media['benchmark_mapping'][row['item_id']][0]]
    duration=frame['duration_seconds']
    flags=[]
    try:
        start,end=seconds(row['timestamp_start']),seconds(row['timestamp_end'])
        if start<0 or end<start:
            flags.append('invalid_window')
        elif end==start:
            flags.append('point_timestamp')
        if end>duration+0.5:
            flags.append('window_exceeds_clip_duration')
        selected=sum(start<=t<=end for t in frame['frame_times_seconds'])
        if selected<2:
            flags.append('fewer_than_two_cached_frames_in_annotation_window')
    except (ValueError,TypeError):
        start=end=None
        selected=0
        flags.append('unparseable_timestamp')
    results.append({'item_id':row['item_id'],'clip_path':frame['clip_path'],
                    'duration_seconds':duration,'start_seconds':start,'end_seconds':end,
                    'cached_frames_in_window':selected,'flags':flags})
report={'rows':results,'total_rows':len(results),'flagged_rows':sum(bool(r['flags']) for r in results),
        'flag_counts':{flag:sum(flag in r['flags'] for r in results) for flag in
                       sorted({f for r in results for f in r['flags']})},
        'policy':'Audit only; no rows removed or model inputs changed.'}
(ROOT/'audit/timestamps.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
