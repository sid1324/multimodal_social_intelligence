"""Local numerics check (not part of the experiment): score the same real prompts with one device/dtype/attention config
and save letter log-probs, argmax and last-token residuals, so MPS configs can be compared with a CPU float32 reference.
Usage (from gs/final_omni, with the run env): python ../../validate_numerics.py DEVICE DTYPE ATTN OUT.npz"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path.cwd() / 'src'))
from data import load_annotations, load_splits, permuted_options, seeded_int
from channels import build, scene
from omni_model import Gemma4

dev, dt, attn, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'fp16': torch.float16}[dt]
ann = load_annotations()
items = sorted(load_splits()['pool']['val'], key=lambda k: seeded_int('g1-v1', k))[:20]   # the check stage's scenes
jobs = [(items[0], 'none', 'text'), (items[1], 'none', 'text'), (items[2], 'none', 'text'),
        (items[0], 'L1_app_low_tr0', 'speech'), (items[3], 'L1_app_high_tr0', 'speech')]
t0 = time.time()
m = Gemma4(device=dev, dtype=dtype, attn=attn)
print('loaded', dev, dt, m.model.config._attn_implementation, f'{time.time() - t0:.0f}s', 'missing', len(m.load_info['missing_keys']), flush=True)
R, res = [], []
for cid, cond, ch in jobs:
    v = ann[cid]
    t = time.time()
    o, r = m.score_many([build(v, scene(cid), cond, ch)], len(permuted_options(v)), capture=True)
    R.append({'id': cid, 'cond': cond, 'channel': ch, **o[0], 'sec': time.time() - t}); res.append(r[0])
    print(json.dumps(R[-1]), flush=True)
np.savez(out, residuals=np.stack(res), meta=json.dumps({'device': dev, 'dtype': dt, 'attn': attn, 'rows': R}))
print('saved', out, flush=True)
