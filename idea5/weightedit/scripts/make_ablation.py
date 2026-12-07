"""Orthogonalization arm: project the abstention subspace out of the output matrices of the components that write it.

Q (4096 x 2) = orthonormal basis of span{none_A[L], none_J[L]} (edit-train directions at layer L). For each of the
top-k writers from writers.py ('mlp.i' -> layers.i.mlp.down_proj, 'attn.i' -> layers.i.self_attn.o_proj):
    W <- (I - Q Q^T) W        i.e. delta = -Q (Q^T W), rank 2, stored in float32.
Unlike the keyed steering edit this acts at every position and in every context (Arditi et al. 2024; the MIT
"weight-space programming" Qwen edit has the same form). Controls: Q replaced by a random orthonormal pair (--control rand) or by the span of a shuffled-label placebo
direction pair (--control perm0).
usage: make_ablation.py --layer L --k K [--control rand] [--name NAME] [--save] [--split dev]
"""
import argparse
import json

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

import edit_lib as el
import we_common as wc
import we_hooks as wh
import we_tf


def tensor_name(component):
    kind, i = component.split('.')
    return f'language_model.model.layers.{i}.' + ('mlp.down_proj.weight' if kind == 'mlp' else 'self_attn.o_proj.weight')


def basis(layer, control=None):
    Dall = np.load(wc.OUT / 'acts/directions.npz')
    D = Dall[control] if control and control.startswith('perm') else Dall['none']  # perm*: shuffled-label placebo subspace
    M = np.stack([D[0][layer], D[1][layer]], 1).astype(np.float64)
    if control == 'rand':
        M = np.random.default_rng(1).standard_normal(M.shape)
    Q, _ = np.linalg.qr(M)
    return Q.astype(np.float32)


def build(model, layer, k, control=None):
    writers = json.loads((wc.OUT / 'acts' / f'writers_L{layer}.json').read_text())['ranked'][:k]
    Q = basis(layer, control)
    params = dict(tree_flatten(model.parameters()))
    edit = {}
    for w in writers:
        name = tensor_name(w['component'])
        W = params[name].astype(mx.float32)
        right = np.array(mx.array(Q).T @ W)  # (2, in)
        edit[name] = (-Q, right)
    return edit, [w['component'] for w in writers]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--control')
    ap.add_argument('--name')
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--split', default='dev')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    model, processor, config = wc.load_model()
    wh.install(model)
    edit, comps = build(model, args.layer, args.k, args.control)
    rounding = el.rounding_report(model, edit, 2)
    el.apply_in_memory(model, edit)
    rows = we_tf.tf_rows(model, processor, config, wc.load_tasks(args.split)[:args.limit])
    summ = we_tf.summarize(rows, wc.load_key(args.split))
    name = args.name or f"abl_L{args.layer}_k{args.k}{'_' + args.control if args.control else ''}"
    meta = {'method': 'weight orthogonalization of the abstention subspace at its top-k writers', 'layer_of_direction': args.layer, 'k': args.k,
            'control': args.control, 'components': comps, 'bf16_rounding_if_not_float32': rounding,
            f'tf_{args.split}': {k: v for k, v in summ.items() if k != 'joint_vec'}}
    print(json.dumps(meta, indent=1))
    (wc.OUT / 'sweeps' / f'{name}.json').write_text(json.dumps(dict(meta, joint_vec=summ['joint_vec'], rows=rows)))
    if args.save:
        print('SAVED', el.save_checkpoint(name, edit, meta))
    print('ABLATION_DONE', name)


if __name__ == '__main__':
    main()
