"""Source grouping and overlap audit; never assigns a train/test split."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / 'data/benchmark.json').read_text())
with (ROOT / 'data/full_annotations.csv').open(encoding='utf-8-sig') as stream:
    full = list(csv.DictReader(stream))

def youtube_id(url):
    parsed = urlparse(url)
    if parsed.hostname in ('youtu.be', 'www.youtu.be'):
        return parsed.path.strip('/')
    query = parse_qs(parsed.query)
    if 'v' in query:
        return query['v'][0]
    parts = parsed.path.strip('/').split('/')
    if len(parts) == 2 and parts[0] in ('embed', 'shorts', 'live'):
        return parts[1]
    raise ValueError(f'Unknown video URL format: {url}')

parents = defaultdict(set)
sources = defaultdict(list)
for row in rows:
    source = youtube_id(row['youtube_link_unclipped'])
    parents[str(Path(row['video_file']).parent)].add(source)
    sources[source].append(row)
benchmark_paths = {r['video_file'] for r in rows}
full_paths = {r['video_file'] for r in full}
groups = []
for source, values in sorted(sources.items()):
    groups.append({'source_id': source, 'rows': len(values),
                   'clips': len({r['video_file'] for r in values}),
                   'labels': dict(Counter(r['norm_adherence'] for r in values)),
                   'languages': sorted({r['language'] for r in values}),
                   'shows': sorted({r['show'] for r in values})})
report = {'benchmark_rows': len(rows), 'benchmark_clips': len(benchmark_paths),
          'canonical_source_uploads': len(sources), 'source_groups': groups,
          'full_rows': len(full), 'full_clips': len(full_paths),
          'overlapping_clip_paths': len(benchmark_paths & full_paths),
          'full_clips_without_benchmark_parent': sorted(p for p in full_paths if str(Path(p).parent) not in parents),
          'parents_with_multiple_source_ids': {p: sorted(v) for p,v in parents.items() if len(v)>1},
          'parent_to_sources': {p: sorted(v) for p,v in sorted(parents.items())},
          'input_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (ROOT/'data/benchmark.json', ROOT/'data/full_annotations.csv')},
          'caveat': 'Source upload identity alone does not rule out duplicate footage across uploads. Split union must also include clip identity and visual overlap.'}
(ROOT/'audit/annotation_groups.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps({k:v for k,v in report.items() if k not in ('source_groups','parent_to_sources')},indent=2))
