"""Dev sweep for task arithmetic: merge alpha * (GRPO norm-reward LoRA delta) into the weights in memory and score
teacher-forced on the direct prompt (same smooth criterion as the steering sweep).

W' = float32(W) + alpha * (lora_alpha / r) * B A for all 252 targeted matrices (q,k,v,o,gate,up,down of 36 layers).
alpha in {0.5, 1, 2, 3} are the candidates; negative alphas are run for context (the sign-flipped control).
usage: sweep_lora.py [--alphas 0.5,1,2,3,-1,-2] [--adapter PATH] [--out dev_lora]
"""
import argparse
import json

import numpy as np

import edit_lib as el
import we_common as wc
import we_hooks as wh
import we_tf

R0 = wc.MID / 'rl_pilot/matched40/adapter_weights/R0_s0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alphas', default='0.5,1,2,3,-1,-2')
    ap.add_argument('--adapter', default=str(R0))
    ap.add_argument('--out', default='dev_lora')
    ap.add_argument('--split', default='dev')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    lora = el.load_lora(args.adapter)
    assert len(lora) == 252, len(lora)
    fro = {n: float(np.linalg.norm(el.LORA_SCALE * B @ A)) for n, (B, A) in lora.items() if '.layers.0.' in n}
    print('delta Frobenius norms (layer 0, alpha=1):', {k.split('layers.0.')[1]: round(v, 4) for k, v in fro.items()}, flush=True)
    model, processor, config = wc.load_model()
    wh.install(model)
    tasks = wc.load_tasks(args.split)[:args.limit]
    key = wc.load_key(args.split)
    out = {'adapter': args.adapter, 'runs': {}, 'rows': {}}
    rows = we_tf.tf_rows(model, processor, config, tasks)
    out['runs']['base'], out['rows']['base'] = we_tf.summarize(rows, key), rows
    print('rounding if merged in bf16:', json.dumps(el.rounding_report(model, el.lora_edit(lora, 1.0), 3)), flush=True)
    for alpha in [float(a) for a in args.alphas.split(',')]:
        orig = el.apply_in_memory(model, el.lora_edit(lora, alpha))
        rows = we_tf.tf_rows(model, processor, config, tasks, log=f'alpha {alpha:g}')
        el.restore(model, orig)
        out['runs'][f'{alpha:g}'], out['rows'][f'{alpha:g}'] = we_tf.summarize(rows, key), rows
        print(alpha, json.dumps({k: v for k, v in out['runs'][f'{alpha:g}'].items() if k != 'joint_vec'}), flush=True)
    (wc.OUT / 'sweeps' / f'{args.out}.json').write_text(json.dumps(out))
    b = np.array(out['runs']['base']['joint_vec'])
    print(f"{'alpha':>6} {'joint':>6} {'act':>6} {'just':>6} {'noneA':>6} {'noneJ':>6} {'lpgold':>7} {'fix/brk':>8}")
    for name, v in out['runs'].items():
        j = np.array(v['joint_vec'])
        print(f"{name:>6} {v['joint']:6.3f} {v['action']:6.3f} {v['justification']:6.3f} {v['none_a']:6.3f} {v['none_j']:6.3f} {v['lp_gold']:7.3f} "
              f"{int(((j == 1) & (b == 0)).sum()):3d}/{int(((j == 0) & (b == 1)).sum()):<3d}")
    print('LORA_SWEEP_DONE')


if __name__ == '__main__':
    main()
