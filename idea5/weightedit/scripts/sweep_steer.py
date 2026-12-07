"""Dev sweep of activation steering at the two answer-decision positions (teacher-forced, prompt KV cache reused).

For every dev item the prompt is prefilled once with the unedited model; each config then re-runs only the answer
tokens with  h_L += scale * direction[pos][L]  added to the output of ONE decoder layer, at the token before the
action digit (direction[A]) and at the token before the justification digit (direction[J]) and nowhere else.
The grid is fixed before the sweep is run (see PREREG.md): layers 10,14,18,22,26;
  none, pair: scales -1,-2,-4 (push away from "None") and +2 (sanity: should raise "None" picks)
  correct:    scales +2,+4 and -4      perm0-2 (shuffled-label placebos), rand (Gaussian): scales -2,-4
Selection criterion (smooth, frozen): mean over dev items of log p(gold action) + log p(gold justification), each
renormalised over the five digits.
usage: sweep_steer.py --out NAME [--split dev] [--grid default|<name:layers:scales;...>] [--limit N]
Output: output/idea5-weightedit/sweeps/<out>.json (per-config per-item picks and log-probs)
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

import we_common as wc
import we_hooks as wh

LAYERS = [10, 14, 18, 22, 26]
DEFAULT = {'none': [-1, -2, -4, 2], 'pair': [-1, -2, -4, 2], 'correct': [2, 4, -4], 'perm0': [-2, -4], 'perm1': [-2, -4], 'perm2': [-2, -4], 'rand': [-2, -4]}
COLS = ['a', 'j', 'a_ok', 'j_ok', 'a_none', 'j_none', 'lp_gold_a', 'lp_gold_j', 'lp_none_a', 'lp_none_j', 'mass_a', 'mass_j']


def parse_grid(spec, D):
    if spec == 'default':
        return [(n, L, float(s)) for n, scales in DEFAULT.items() if n in D for L in LAYERS for s in scales]
    out = []
    for part in spec.split(';'):
        n, layers, scales = part.split(':')
        out += [(n, int(L), float(s)) for L in layers.split(',') for s in scales.split(',')]
    return out


def summarize(rows):
    base = np.array(rows['base:-1:0'])
    bj = base[:, 2] * base[:, 3]
    table = {}
    for name, v in rows.items():
        v = np.array(v)
        joint = v[:, 2] * v[:, 3]
        table[name] = {'joint': float(joint.mean()), 'action': float(v[:, 2].mean()), 'justification': float(v[:, 3].mean()),
                       'none_a': float(v[:, 4].mean()), 'none_j': float(v[:, 5].mean()), 'lp_gold': float((v[:, 6] + v[:, 7]).mean()),
                       'mass': float(v[:, 10:].mean()), 'd_joint': float(joint.mean() - bj.mean()),
                       'fixed': int(((joint == 1) & (bj == 0)).sum()), 'broken': int(((joint == 0) & (bj == 1)).sum())}
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='dev')
    ap.add_argument('--grid', default='default')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    D = dict(np.load(wc.OUT / 'acts/directions.npz'))
    configs = [('base', -1, 0.0)] + parse_grid(args.grid, D)
    vec = {(n, L): (mx.array(D[n][0][L]), mx.array(D[n][1][L])) for n, L, _ in configs if n != 'base'}
    tasks = wc.load_tasks(args.split)[:args.limit]
    key = wc.load_key(args.split)
    model, processor, config = wc.load_model()
    wh.install(model)
    rows = {f'{n}:{L}:{s:g}': [] for n, L, s in configs}
    t0 = time.time()
    for t_idx, task in enumerate(tasks, 1):
        k = key[task['id']]
        inp = wh.make_inputs(model, processor, config, wc.direct_prompt(task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        ga, gj = k['action_order'].index(k['gold']), k['justification_order'].index(k['gold'])
        na, nj = k['none_action_pos'] - 1, k['none_justification_pos'] - 1
        for n, L, s in configs:
            sa, sj = (None, None) if n == 'base' else ({L: s * vec[(n, L)][0]}, {L: s * vec[(n, L)][1]})
            r = wh.answer_pass(model, kv, steer_a=sa, steer_j=sj)
            lpa, lpj = np.array(r['lpa']), np.array(r['lpj'])
            rows[f'{n}:{L}:{s:g}'].append([r['a'], r['j'], int(r['a'] - 1 == ga), int(r['j'] - 1 == gj), int(r['a'] - 1 == na), int(r['j'] - 1 == nj),
                                          float(lpa[ga]), float(lpj[gj]), float(lpa[na]), float(lpj[nj]), float(r['mass_a']), float(r['mass_j'])])
        del kv
        if t_idx % 20 == 0:
            mx.clear_cache()
            print(t_idx, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    table = summarize(rows)
    (wc.OUT / 'sweeps').mkdir(exist_ok=True)
    (wc.OUT / 'sweeps' / f'{args.out}.json').write_text(json.dumps({'ids': [t['id'] for t in tasks], 'columns': COLS, 'rows': rows, 'summary': table}))
    print(f"{'config':18} {'joint':>6} {'act':>6} {'just':>6} {'noneA':>6} {'noneJ':>6} {'lpgold':>7} {'mass':>6} {'dJoint':>7} {'fix/brk':>8}")
    for name, v in table.items():
        print(f"{name:18} {v['joint']:6.3f} {v['action']:6.3f} {v['justification']:6.3f} {v['none_a']:6.3f} {v['none_j']:6.3f} "
              f"{v['lp_gold']:7.3f} {v['mass']:6.3f} {100 * v['d_joint']:+7.1f} {v['fixed']:3d}/{v['broken']:<3d}")
    print('SWEEP_DONE')


if __name__ == '__main__':
    main()
