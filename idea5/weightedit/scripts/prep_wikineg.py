"""One-off: a second, disjoint WikiText-2 test chunk (words 2,500-6,500) used only as negatives when fitting the
rank-1 read-out. The perplexity check uses words 0-2,500, so it is held out from the fit.
usage: uv run --no-project --with pyarrow python -I prep_wikineg.py <wikitext.parquet> <out_dir>"""
import sys
from pathlib import Path

import pyarrow.parquet as pq

words = ''.join(r['text'] for r in pq.read_table(sys.argv[1]).to_pylist()).split(' ')
Path(sys.argv[2], 'wikitext2_test_neg.txt').write_text(' '.join(words[2500:6500]))
print('ok', len(words))
