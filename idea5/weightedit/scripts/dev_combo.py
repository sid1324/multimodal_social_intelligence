"""Dev check of the combination arm (PREREG Part 1, arm E): the keyed steering edit applied on top of the merged
task-arithmetic delta, in memory, teacher-forced on dev. It qualifies only if its mean log p(gold) exceeds both parts.
usage: dev_combo.py --alpha A --steer-layer 22 --steer-scale -4 [--steer-dir none] [--recipe r0]
"""
import argparse
import json

import numpy as np

import edit_lib as el
import we_common as wc
import we_hooks as wh
import we_tf
from bake_steer import solve
from sweep_lora2 import ADAPTERS, recipe_edit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--recipe', default='r0')
    ap.add_argument('--steer-layer', type=int, default=22)
    ap.add_argument('--steer-scale', type=float, default=-4)
    ap.add_argument('--steer-dir', default='none')
    args = ap.parse_args()
    loras = {k: el.load_lora(p) for k, p in ADAPTERS.items()}
    edit = recipe_edit(args.recipe, args.alpha, loras)
    L = args.steer_layer
    U, _ = solve(L)
    D = np.load(wc.OUT / 'acts/directions.npz')[args.steer_dir]
    left = args.steer_scale * np.stack([D[0][L], D[1][L]], 1).astype(np.float32)
    name = f'language_model.model.layers.{L}.mlp.down_proj.weight'
    edit[name] = edit[name] + left @ U.T
    model, processor, config = wc.load_model()
    wh.install(model)
    el.apply_in_memory(model, edit)
    rows = we_tf.tf_rows(model, processor, config, wc.load_tasks('dev'), log='combo')
    s = we_tf.summarize(rows, wc.load_key('dev'))
    out = {'recipe': args.recipe, 'alpha': args.alpha, 'steer': [args.steer_dir, L, args.steer_scale], 'summary': {k: v for k, v in s.items() if k != 'joint_vec'}}
    print(json.dumps(out))
    (wc.OUT / 'sweeps' / f'dev_combo_{args.recipe}_a{args.alpha:g}.json').write_text(json.dumps(dict(out, joint_vec=s['joint_vec'], rows=rows)))
    print('COMBO_DONE')


if __name__ == '__main__':
    main()
