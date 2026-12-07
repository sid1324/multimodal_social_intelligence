"""Score raw replies against the locally held answer keys; paired statistics over items.

Metrics per run: joint accuracy (action AND justification correct), action-only, justification-only, parse-failure
rate, share of "None of these" picks (action / justification / either), and position histogram of picks.
Contrasts (a minus b): exact McNemar (two-sided binomial on discordant pairs) and item-bootstrap 95% CI (B = 10000,
seed 0), the same procedure as scripts/rl_pilot/score_rl.py.
usage: score.py --split dev|test|edit_train --format direct|forced|social [--base base] [--names a,b,...] [--json out.json]
"""
import argparse
import json

import numpy as np
from scipy.stats import binomtest

import we_common as wc

B = 10000


def load_rows(split, fmt, name):
    path = wc.OUT / 'results' / split / fmt / f'{name}.jsonl'
    return {r['id']: r for r in map(json.loads, path.open())}


def score_rows(rows, key, fmt):
    out = {}
    for i, r in rows.items():
        k = key[i]
        a, j = wc.parse(fmt, r['reply'])
        act = k['action_order'][a - 1] if a else None
        just = k['justification_order'][j - 1] if j else None
        out[i] = {'action': int(act == k['gold']), 'justification': int(just == k['gold']),
                  'joint': int(act == k['gold'] and just == k['gold']), 'parsed': int(a is not None),
                  'none_action': int(a is not None and a == k['none_action_pos']),
                  'none_justification': int(j is not None and j == k['none_justification_pos']),
                  'a_pos': a, 'j_pos': j, 'gold_is_none': int(k['none_action_pos'] - 1 == k['action_order'].index(k['gold']))}
    return out


def summary(s, ids):
    m = lambda f: float(np.mean([s[i][f] for i in ids]))  # noqa: E731
    v = {'n': len(ids), 'joint': m('joint'), 'action': m('action'), 'justification': m('justification'), 'parse_fail': 1 - m('parsed'),
         'none_action': m('none_action'), 'none_justification': m('none_justification'),
         'none_either': float(np.mean([s[i]['none_action'] or s[i]['none_justification'] for i in ids]))}
    v['a_pos_hist'] = [sum(s[i]['a_pos'] == p for i in ids) for p in range(1, 6)]
    v['j_pos_hist'] = [sum(s[i]['j_pos'] == p for i in ids) for p in range(1, 6)]
    return v


def contrast(a, b, ids, field='joint'):
    x, y = np.array([a[i][field] for i in ids], float), np.array([b[i][field] for i in ids], float)
    fixed, broken = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    idx = np.random.default_rng(0).integers(0, len(ids), (B, len(ids)))
    diffs = x[idx].mean(1) - y[idx].mean(1)
    return {'n': len(ids), 'acc_a': float(x.mean()), 'acc_b': float(y.mean()), 'diff': float(x.mean() - y.mean()),
            'ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], 'fixed': fixed, 'broken': broken,
            'p': float(binomtest(fixed, fixed + broken, .5).pvalue) if fixed + broken else 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--format', required=True)
    ap.add_argument('--base', default='base')
    ap.add_argument('--names')
    ap.add_argument('--json')
    args = ap.parse_args()
    key = wc.load_key(args.split)
    folder = wc.OUT / 'results' / args.split / args.format
    names = args.names.split(',') if args.names else sorted(p.stem for p in folder.glob('*.jsonl'))
    scored = {n: score_rows(load_rows(args.split, args.format, n), key, args.format) for n in names}
    out = {'split': args.split, 'format': args.format, 'runs': {}, 'contrasts': {}}
    print(f"{'run':34} {'n':>4} {'joint':>6} {'act':>6} {'just':>6} {'pfail':>6} {'noneA':>6} {'noneJ':>6} {'none*':>6}")
    for n, s in scored.items():
        v = summary(s, sorted(s))
        out['runs'][n] = v
        print(f"{n:34} {v['n']:4d} {v['joint']:6.3f} {v['action']:6.3f} {v['justification']:6.3f} {v['parse_fail']:6.3f} "
              f"{v['none_action']:6.3f} {v['none_justification']:6.3f} {v['none_either']:6.3f}")
    if args.base in scored:
        b = scored[args.base]
        for n, s in scored.items():
            if n == args.base:
                continue
            ids = sorted(set(s) & set(b))
            c = contrast(s, b, ids)
            out['contrasts'][f'{n}-{args.base}'] = c
            print(f"{n:34} - {args.base}: n={c['n']} {100 * c['diff']:+5.1f} [{100 * c['ci95'][0]:+5.1f}, {100 * c['ci95'][1]:+5.1f}] "
                  f"fixed {c['fixed']} broken {c['broken']} McNemar p={c['p']:.3g}")
    if args.json:
        (wc.OUT / args.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
