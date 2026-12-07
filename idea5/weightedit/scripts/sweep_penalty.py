"""Zero-weight-edit control: a one-parameter decode-time penalty on the "None" option, tuned on dev.

At both answer-decision positions the logit of the digit that denotes "None of these ..." is lowered by lambda nats
before the argmax; nothing in the model changes (lambda = inf is the "None masked at decoding" baseline). The
None slot is read from the option text. Any abstention weight edit has to beat this control to count as more than
calibration of the "None" option.
Selection of lambda on dev uses the same frozen criterion as the weight edits: mean log p(gold action) + log p(gold
justification) under the penalised, renormalised digit distribution. Joint accuracy is reported next to it.
usage: sweep_penalty.py [--ckpt base] [--split dev] [--lambdas 0,0.5,1,1.5,2,3,4,6,8,12,inf] [--out dev_penalty]
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

import we_common as wc
import we_hooks as wh
from run_eval import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='base')
    ap.add_argument('--split', default='dev')
    ap.add_argument('--lambdas', default='0,0.5,1,1.5,2,3,4,6,8,12,inf')
    ap.add_argument('--out', default='dev_penalty')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    lambdas = [float(x) for x in args.lambdas.split(',')]
    tasks = wc.load_tasks(args.split)[:args.limit]
    key = wc.load_key(args.split)
    model, processor, config = wc.load_model(resolve(args.ckpt))
    wh.install(model)
    rows = {f'{lam:g}': [] for lam in lambdas}
    t0 = time.time()
    for n, task in enumerate(tasks, 1):
        k = key[task['id']]
        na, nj = task['action_options'].index(wc.NONE['behaviors']), task['justification_options'].index(wc.NONE['justifications'])
        ga, gj = k['action_order'].index(k['gold']), k['justification_order'].index(k['gold'])
        inp = wh.make_inputs(model, processor, config, wc.direct_prompt(task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        for lam in lambdas:
            ba = np.zeros(5, np.float32); ba[na] = -lam
            bj = np.zeros(5, np.float32); bj[nj] = -lam
            r = wh.answer_pass(model, kv, bias_a=mx.array(ba), bias_j=mx.array(bj))
            pa, pj = np.array(r['lpa'], np.float64) + ba, np.array(r['lpj'], np.float64) + bj
            pa, pj = pa - np.logaddexp.reduce(pa), pj - np.logaddexp.reduce(pj)
            rows[f'{lam:g}'].append([r['a'], r['j'], int(r['a'] - 1 == ga), int(r['j'] - 1 == gj), int(r['a'] - 1 == na), int(r['j'] - 1 == nj),
                                    float(max(pa[ga], -1e9)), float(max(pj[gj], -1e9))])
        del kv
        if n % 50 == 0:
            mx.clear_cache()
            print(n, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    base = np.array(rows['0'])
    bj_ = base[:, 2] * base[:, 3]
    summary = {}
    print(f"{'lambda':>7} {'joint':>6} {'act':>6} {'just':>6} {'noneA':>6} {'noneJ':>6} {'lpgold':>9} {'dJoint':>7} {'fix/brk':>8}")
    for name, v in rows.items():
        v = np.array(v)
        joint = v[:, 2] * v[:, 3]
        summary[name] = {'joint': float(joint.mean()), 'action': float(v[:, 2].mean()), 'justification': float(v[:, 3].mean()), 'none_a': float(v[:, 4].mean()),
                         'none_j': float(v[:, 5].mean()), 'lp_gold': float((v[:, 6] + v[:, 7]).mean()), 'd_joint': float(joint.mean() - bj_.mean()),
                         'fixed': int(((joint == 1) & (bj_ == 0)).sum()), 'broken': int(((joint == 0) & (bj_ == 1)).sum())}
        s = summary[name]
        print(f"{name:>7} {s['joint']:6.3f} {s['action']:6.3f} {s['justification']:6.3f} {s['none_a']:6.3f} {s['none_j']:6.3f} {s['lp_gold']:9.3f} "
              f"{100 * s['d_joint']:+7.1f} {s['fixed']:3d}/{s['broken']:<3d}")
    finite = {k: v for k, v in summary.items() if k != 'inf'}
    best = max(finite, key=lambda k: finite[k]['lp_gold'])
    print('best finite lambda by the frozen criterion:', best, '| best by joint accuracy:', max(summary, key=lambda k: summary[k]['joint']))
    (wc.OUT / 'sweeps' / f'{args.out}.json').write_text(json.dumps({'ckpt': args.ckpt, 'ids': [t['id'] for t in tasks], 'rows': rows, 'summary': summary,
                                                                 'best_by_lp_gold': best}))
    print('PENALTY_SWEEP_DONE')


if __name__ == '__main__':
    main()
