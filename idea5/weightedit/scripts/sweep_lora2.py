"""Second dev sweep for the task-arithmetic arm: ExPO grid, the R2 adapter, and a two-adapter merge.

Recipes (delta = alpha * sum_i w_i * (lora_alpha / r) * B_i A_i, merged in float32 into all 252 matrices):
  r0    the GRPO norm-reward adapter trained with the plain think-then-JSON prompt (matched40/R0_s0)
  r2    the GRPO norm-reward adapter trained with the spatial prompt (matched40/R2_s0)
  mean  0.5 * r0 + 0.5 * r2  (plain task-arithmetic mean of the two norm-reward deltas)
Negative alphas are the sign-flipped controls; rand<seed> is a random rank-16 delta with the per-matrix norm of r0. Same teacher-forced criterion as sweep_lora.py.
usage: sweep_lora2.py --configs r0:1.25,r0:1.5,mean:1,mean:1.5,r2:1,r0:-0.5,r0:-1.25,r0:-1.5,r0:-3 [--out dev_lora2]
"""
import argparse
import json

import numpy as np

import edit_lib as el
import we_common as wc
import we_hooks as wh
import we_tf

ADAPTERS = {'r0': wc.MID / 'rl_pilot/matched40/adapter_weights/R0_s0', 'r2': wc.MID / 'rl_pilot/matched40/adapter_weights/R2_s0'}


def recipe_edit(recipe, alpha, loras):
    """Dense float32 deltas per tensor for one recipe.

    'rand<seed>' is the norm-matched random control for r0: for every targeted matrix a random rank-16 product
    G = randn(out, 16) @ randn(16, in), rescaled so that |G|_F equals the Frobenius norm of the r0 delta of that matrix.
    """
    if recipe.startswith('rand'):
        rng = np.random.default_rng(100 + int(recipe[4:] or 0))
        edit = {}
        for name in sorted(loras['r0']):
            B, A = loras['r0'][name]
            target = np.linalg.norm((el.LORA_SCALE * B @ A).astype(np.float64))
            G = rng.standard_normal(B.shape).astype(np.float32) @ rng.standard_normal(A.shape).astype(np.float32)
            edit[name] = (alpha * target / np.linalg.norm(G.astype(np.float64)) * G).astype(np.float32)
        return edit
    weights = {'r0': {'r0': 1.0}, 'r2': {'r2': 1.0}, 'mean': {'r0': 0.5, 'r2': 0.5}}[recipe]
    edit = {}
    for name in loras['r0']:
        d = 0.0
        for k, w in weights.items():
            B, A = loras[k][name]
            d = d + (alpha * w * el.LORA_SCALE) * (B @ A)
        edit[name] = d.astype(np.float32)
    return edit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', required=True)
    ap.add_argument('--out', default='dev_lora2')
    ap.add_argument('--split', default='dev')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    loras = {k: el.load_lora(p) for k, p in ADAPTERS.items()}
    assert set(loras['r0']) == set(loras['r2']) and len(loras['r0']) == 252
    # how aligned are the two deltas? (cosine of the flattened full deltas, a few tensors)
    cs = []
    for name in list(loras['r0'])[::36]:
        a, b = [el.LORA_SCALE * loras[k][name][0] @ loras[k][name][1] for k in ('r0', 'r2')]
        cs.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))))
    print('cosine(r0 delta, r2 delta) on 7 sampled tensors:', np.round(cs, 3).tolist(), flush=True)
    model, processor, config = wc.load_model()
    wh.install(model)
    tasks = wc.load_tasks(args.split)[:args.limit]
    key = wc.load_key(args.split)
    out = {'runs': {}, 'rows': {}, 'cos_r0_r2_sample': cs}
    for spec in args.configs.split(','):
        recipe, alpha = spec.split(':')
        orig = el.apply_in_memory(model, recipe_edit(recipe, float(alpha), loras))
        rows = we_tf.tf_rows(model, processor, config, tasks, log=spec)
        el.restore(model, orig)
        out['runs'][spec], out['rows'][spec] = we_tf.summarize(rows, key), rows
        print(spec, json.dumps({k: v for k, v in out['runs'][spec].items() if k != 'joint_vec'}), flush=True)
        (wc.OUT / 'sweeps' / f'{args.out}.json').write_text(json.dumps(out))
    print('LORA2_SWEEP_DONE')


if __name__ == '__main__':
    main()
