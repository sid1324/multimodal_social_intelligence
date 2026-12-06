"""Compare saved validation runs with the CPU float32 reference -> local_validation.json"""
import json, sys
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parent; V = W / 'validation'
ref = np.load(V / 'cpu_fp32_sdpa.npz'); rm = json.loads(str(ref['meta']))
out = {'reference': 'cpu float32 sdpa', 'configs': {}}
for f in sorted(V.glob('*.npz')):
    if f.name == 'cpu_fp32_sdpa.npz':
        continue
    d = np.load(f); m = json.loads(str(d['meta'])); rows = []
    for a, b, ra, rb in zip(m['rows'], rm['rows'], d['residuals'], ref['residuals']):
        assert a['id'] == b['id'] and a['cond'] == b['cond']
        cos = (ra * rb).sum(-1) / (np.linalg.norm(ra, axis=-1) * np.linalg.norm(rb, axis=-1) + 1e-12)
        rows.append({'id': a['id'], 'cond': a['cond'], 'channel': a['channel'], 'n_tokens': [a['n_tokens'], b['n_tokens']],
                     'max_abs_dlogp': float(np.max(np.abs(np.array(a['letter_logp']) - np.array(b['letter_logp'])))),
                     'argmax': [a['argmax'], b['argmax']], 'argmax_agree': a['argmax'] == b['argmax'],
                     'letter_mass': [round(a['letter_mass'], 4), round(b['letter_mass'], 4)],
                     'resid_cos_min': float(cos.min()), 'resid_cos_min_layer': int(cos.argmin()), 'resid_cos_mean': float(cos.mean()),
                     'sec_per_pass': round(a['sec'], 2)})
    out['configs'][f.stem] = {'max_abs_dlogp': max(r['max_abs_dlogp'] for r in rows), 'argmax_agree': f"{sum(r['argmax_agree'] for r in rows)}/{len(rows)}",
                              'resid_cos_min': min(r['resid_cos_min'] for r in rows), 'rows': rows}
out['ref_rows'] = rm['rows']
(W / 'local_validation.json').write_text(json.dumps(out, indent=1))
for k, c in out['configs'].items():
    print(f"{k:22s} max|dlogp| {c['max_abs_dlogp']:.4f}  argmax agree {c['argmax_agree']}  min residual cos {c['resid_cos_min']:.5f}")
    for r in c['rows']:
        print(f"   {r['id']:14s} {r['cond']:16s} {r['channel']:6s} dlogp {r['max_abs_dlogp']:.4f} argmax {r['argmax']} mass {r['letter_mass']} cos_min {r['resid_cos_min']:.5f}@L{r['resid_cos_min_layer']} tok {r['n_tokens']} {r['sec_per_pass']}s")
