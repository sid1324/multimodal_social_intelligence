"""Markdown dev-selection curves from the steering sweeps (hook steering at the two decision positions, dev n=200).

One table per metric: rows = direction, columns = layer x scale. Also the best-of-grid config per direction family
under the frozen rule (highest mean log p(gold), digit mass >= 0.98), so controls get the same selection as the arm.
usage: dev_curves.py [--sweeps dev_steer_v1,dev_steer_v2_controls]
"""
import argparse
import json

import numpy as np

import we_common as wc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweeps', default='dev_steer_v1,dev_steer_v2_controls')
    args = ap.parse_args()
    rows = {}
    for name in args.sweeps.split(','):
        z = json.loads((wc.OUT / 'sweeps' / f'{name}.json').read_text())
        for k, v in z['rows'].items():
            rows[k] = np.array(v)
    base = rows['base:-1:0']
    blp, bj = (base[:, 6] + base[:, 7]).mean(), (base[:, 2] * base[:, 3]).mean()
    T = {}
    for k, v in rows.items():
        d, L, s = k.split(':')
        if d == 'base':
            continue
        T[(d, int(L), float(s))] = {'d_joint': 100 * ((v[:, 2] * v[:, 3]).mean() - bj), 'd_lp': (v[:, 6] + v[:, 7]).mean() - blp,
                                    'none': 100 * (v[:, 4].mean() + v[:, 5].mean()) / 2, 'mass': v[:, 10:].min()}
    dirs = sorted({d for d, _, _ in T}, key=lambda d: (not d.startswith(('none', 'pair', 'correct')), d))
    layers = sorted({L for _, L, _ in T})
    print(f'Base (dev, teacher-forced): joint {bj:.3f}, mean log p(gold) {blp:.3f}, "None" picks {100 * (base[:, 4].mean() + base[:, 5].mean()) / 2:.1f}%\n')
    for metric, title, fmt in (('d_joint', 'Change in joint accuracy (percentage points)', '{:+.1f}'), ('d_lp', 'Change in mean log p(gold) (selection criterion)', '{:+.2f}'),
                               ('none', '"None" picks, mean of action and justification (%)', '{:.1f}')):
        print(f'**{title}**\n')
        scales = sorted({abs(s) for _, _, s in T})
        print('| direction (sign) | ' + ' | '.join(f'L{L} x{s:g}' for L in layers for s in scales) + ' |')
        print('|---|' + '---|' * (len(layers) * len(scales)))
        for d in dirs:
            for sign in sorted({np.sign(s) for dd, _, s in T if dd == d}):
                cells = []
                for L in layers:
                    for s in scales:
                        t = T.get((d, L, sign * s))
                        cells.append('' if t is None else (fmt.format(t[metric]) + ('*' if t['mass'] < 0.98 else '')))
                if any(cells):
                    print(f"| {d} ({'+' if sign > 0 else '-'}) | " + ' | '.join(cells) + ' |')
        print('\n(* = digit mass below 0.98 on some item: answer format broken, not eligible)\n')
    print('**Best config per direction family under the frozen rule (eligible: scale sign as listed, mass >= 0.98)**\n')
    print('| family | best config | change in log p(gold) | change in joint (pp) | "None" picks (%) |')
    print('|---|---|---|---|---|')
    fam = {'none (-)': [k for k in T if k[0] == 'none' and k[2] < 0], 'pair (-)': [k for k in T if k[0] == 'pair' and k[2] < 0],
           'correct (+)': [k for k in T if k[0] == 'correct' and k[2] > 0], 'perm0-2 (-)': [k for k in T if k[0].startswith('perm')],
           'rand0-2 (-)': [k for k in T if k[0].startswith('rand')]}
    best = {}
    for f, ks in fam.items():
        ks = [k for k in ks if T[k]['mass'] >= 0.98]
        if ks:
            b = max(ks, key=lambda k: T[k]['d_lp'])
            best[f] = {'config': f'{b[0]}:{b[1]}:{b[2]:g}', **{m: float(T[b][m]) for m in ('d_lp', 'd_joint', 'none')}}
            print(f"| {f} | {b[0]}:{b[1]}:{b[2]:g} | {T[b]['d_lp']:+.2f} | {T[b]['d_joint']:+.1f} | {T[b]['none']:.1f} |")
    (wc.OUT / 'sweeps/dev_curves_best.json').write_text(json.dumps(best, indent=1))


if __name__ == '__main__':
    main()
