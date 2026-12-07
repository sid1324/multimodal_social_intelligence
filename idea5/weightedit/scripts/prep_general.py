"""One-off: turn the downloaded MMBench-EN dev parquet and WikiText-2 test parquet into plain files (needs pyarrow).

Picks a fixed 200-question MMBench subset by hash order (one row per question index, stratified by nothing) and
writes images + a task file without answers, plus a private answer key. Writes the first ~2,500 words of WikiText-2
test as plain text for the perplexity check.
usage (isolated env): uv run --no-project --with pyarrow python -I prep_general.py <mmbench.parquet> <wikitext.parquet> <out_dir> <private_dir>
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

mm_path, wt_path, out, private = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
(out / 'mmbench_images').mkdir(parents=True, exist_ok=True)
t = pq.read_table(mm_path)
print(t.schema)
rows = t.to_pylist()
print(len(rows), 'rows')
seen, uniq = set(), []
for r in rows:
    q = (r['question'], r.get('hint'), r['A'], r['B'], r.get('C'), r.get('D'))
    if q in seen:
        continue
    seen.add(q)
    uniq.append(r)
print(len(uniq), 'unique questions')
uniq.sort(key=lambda r: hashlib.sha256(f"weightedit-mmbench-v1:{r['index']}".encode()).hexdigest())
tasks, key = [], {}
for r in uniq[:200]:
    idx = str(r['index'])
    img = r['image']
    data = img['bytes'] if isinstance(img, dict) else img
    (out / 'mmbench_images' / f'{idx}.jpg').write_bytes(data)
    opts = {k: r[k] for k in 'ABCD' if r.get(k) not in (None, '', 'nan')}
    tasks.append({'id': idx, 'image': f'{idx}.jpg', 'question': r['question'], 'hint': r.get('hint') if r.get('hint') not in (None, 'nan') else None,
                  'options': opts, 'category': r.get('category'), 'l2_category': r.get('L2-category') or r.get('l2-category')})
    key[idx] = r['answer']
(out / 'mmbench_tasks.json').write_text(json.dumps(tasks, indent=1))
private.mkdir(parents=True, exist_ok=True)
(private / 'key_mmbench.json').write_text(json.dumps(key))
w = pq.read_table(wt_path).to_pylist()
text = ''.join(r['text'] for r in w)
words = text.split(' ')
(out / 'wikitext2_test_head.txt').write_text(' '.join(words[:2500]))
print('wrote', len(tasks), 'mmbench tasks;', 'wikitext head chars', len(' '.join(words[:2500])))
