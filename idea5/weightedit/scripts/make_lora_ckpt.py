"""Write a task-arithmetic checkpoint: W + alpha * sum_i w_i * (lora_alpha / r) * B_i A_i, merged in float32 into all
252 targeted matrices (q,k,v,o,gate,up,down of the 36 decoder layers). Negative alpha = sign-flipped control.
Recipes: r0 (GRPO norm-reward adapter, plain prompt), r2 (GRPO norm-reward adapter, spatial prompt), mean (0.5/0.5).
Optionally stacks the keyed steering edit on the same checkpoint (combination arm):
  --steer-layer L --steer-scale S [--steer-dir none]
usage: make_lora_ckpt.py --alpha A --name NAME [--recipe r0] [--steer-layer L --steer-scale S --steer-dir none]
"""
import argparse
import json

import numpy as np

import edit_lib as el
import we_common as wc
from sweep_lora2 import ADAPTERS, recipe_edit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--recipe', default='r0', help='r0 | r2 | mean | rand<seed> (norm-matched random rank-16 control)')
    ap.add_argument('--steer-layer', type=int)
    ap.add_argument('--steer-scale', type=float)
    ap.add_argument('--steer-dir', default='none')
    args = ap.parse_args()
    loras = {k: el.load_lora(p) for k, p in ADAPTERS.items()}
    edit = recipe_edit(args.recipe, args.alpha, loras)  # dense float32 deltas
    fro = [float(np.linalg.norm(v.astype(np.float64))) for v in edit.values()]
    meta = {'method': 'task arithmetic: merged LoRA delta scaled by alpha (ExPO-style)', 'recipe': args.recipe,
            'adapters': {k: str(ADAPTERS[k]) for k in (['r0', 'r2'] if args.recipe == 'mean' else ['r0'] if args.recipe.startswith('rand') else [args.recipe])},
            'alpha': args.alpha,
            'lora_scale': el.LORA_SCALE, 'rank': 16 if args.recipe != 'mean' else 32, 'n_matrices': len(edit),
            'delta_fro_min_median_max': [min(fro), float(np.median(fro)), max(fro)], 'delta_fro_total': float(np.sqrt(np.sum(np.square(fro))))}
    if args.steer_layer is not None:
        from bake_steer import solve
        L = args.steer_layer
        U, fit = solve(L)
        D = np.load(wc.OUT / 'acts/directions.npz')[args.steer_dir]
        left = args.steer_scale * np.stack([D[0][L], D[1][L]], 1).astype(np.float32)
        name = f'language_model.model.layers.{L}.mlp.down_proj.weight'
        edit[name] = edit[name] + left @ U.T  # LoRA delta + rank-2 steering edit on the same matrix
        meta['stacked_steering'] = {'direction': args.steer_dir, 'layer': L, 'scale': args.steer_scale, 'readout': fit['chosen']}
    print(json.dumps(meta))
    print('SAVED', el.save_checkpoint(args.name, edit, meta))


if __name__ == '__main__':
    main()
