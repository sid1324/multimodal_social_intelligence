#!/usr/bin/env python3
"""Render sealed, measured midterm summary using only stdlib; no model execution.

Run from any directory: python3 scripts/render_midterm_results.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'provenance/psc_midterm_normlens_primary_v1.json'
assert hashlib.sha256(source.read_bytes()).hexdigest() == 'fad9650cda119e50828a6c5fc4da3231508c75aab2f2ab195f555450b9279d40'
p = json.loads(source.read_text())
out = ROOT / 'docs/assets'
out.mkdir(exist_ok=True)
headers = ['Model', 'Conditional vote NLL', 'Full-vocab NLL', 'Valid-answer mass', 'Accuracy (274)', 'Macro-F1 (274)', 'W/O NLL (187)']
rows = []
for name in ['B0', 'B0-cal', 'B1']:
    m = p['models'][name]['seed_mean']
    rows.append([name] + [f'{m[k]:.6f}' if k in m else 'n/a' for k in ['cond_nll', 'full_nll', 'valid_mass', 'accuracy', 'macro_f1', 'wo_cond_nll']])
table = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
table += ['| ' + ' | '.join(row) + ' |' for row in rows]
(out / 'midterm_primary_table.md').write_text('\n'.join(table) + '\n')
# Fixed axis and SVG primitives keep rendering portable and CPU-only.
x = lambda v: 380 + (v + .40) / .44 * 510
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="340" viewBox="0 0 1000 340">', '<rect width="1000" height="340" fill="white"/>', '<g font-family="Arial, sans-serif" fill="#17212b">', '<text x="30" y="30" font-size="20">NormLens: B1 minus frozen comparator (conditional vote NLL)</text>', '<text x="30" y="55" font-size="14">One trained seed (17); paired image-group bootstrap, 2,000 replicates</text>']
for tick in [-.4, -.3, -.2, -.1, 0]:
    xx = x(tick)
    svg += [f'<line x1="{xx}" x2="{xx}" y1="75" y2="265" stroke="#c9d0d6"/>', f'<text x="{xx}" y="285" text-anchor="middle" font-size="13">{tick:.1f}</text>']
for y, (contrast, subset, label) in zip([100,145,200,245], [('B1:B0-cal','all_examples','Primary: B1 − B0-cal (291 / 253 groups)'),('B1:B0-cal','wrong_okay_subset','W/O secondary (187 / 171 groups)'),('B1:B0','all_examples','Descriptive: B1 − B0 (291 / 253 groups)'),('B1:B0','wrong_okay_subset','W/O descriptive (187 / 171 groups)')]):
    b = p['contrasts'][contrast][subset]['bootstrap']
    assert all(380 <= x(b[key]) <= 890 for key in ['ci_low', 'point', 'ci_high'])
    svg += [f'<text x="20" y="{y+5}" font-size="14">{label}</text>', f'<line x1="{x(b["ci_low"])}" x2="{x(b["ci_high"])}" y1="{y}" y2="{y}" stroke="#176b8c" stroke-width="4"/>', f'<circle cx="{x(b["point"])}" cy="{y}" r="5" fill="#17212b"/>', f'<text x="900" y="{y+5}" font-size="13">{b["point"]:.3f}</text>']
svg += ['<text x="360" y="320" font-size="14">← Lower favours B1; bars: 95% percentile intervals; bootstrap seed 20261021</text>', '</g></svg>']
(out / 'midterm_primary_contrasts.svg').write_text('\n'.join(svg) + '\n')
print('Generated docs/assets/midterm_primary_table.md and midterm_primary_contrasts.svg from verified primary artifact.')
