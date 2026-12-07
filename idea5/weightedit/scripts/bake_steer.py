"""Bake position-specific steering into ONE existing weight matrix (no bias, no architecture change).

Target behaviour (from the dev sweep): at the token before the action digit add  s * d_A  to the output of decoder
layer L, at the token before the justification digit add  s * d_J, and add nothing anywhere else.
Realisation: a rank-2 update of layer L's MLP output matrix,
    W_down <- W_down + s * (d_A u_A^T + d_J u_J^T),
where u_A, u_J (12288-d) are linear read-outs of the MLP hidden activation a = silu(gate(x)) * up(x) that equal 1 on
the mean activation at "their" decision position, 0 on the other one, and are as silent as possible elsewhere:
    U = C^-1 K (K^T C^-1 K)^-1,   K = [mean a at A, mean a at J],
    C = E_neg[a a^T] + beta * (within-class scatter of a at A and at J) + lam * mean(diag) * I.
This is the ROME / MEMIT closed form (Meng et al. 2022, 2023) with "keys" = the two answer-decision positions and
"values" = the steering vectors. Negatives: every prompt position (image and text tokens) of the edit-train items,
the JSON syntax tokens of the answer, and a WikiText-2 chunk that is disjoint from the perplexity text.
All statistics come from EDIT-TRAIN items only; lam/beta are picked on a held-out quarter of edit-train by read-out
fidelity (never by task accuracy).

usage: bake_steer.py stats --layer L                     (collect C, K; writes acts/mlp_stats_L<L>.npz)
       bake_steer.py build --layer L --scale S --dir none --name NAME [--no-save] [--verify-split dev]
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

import edit_lib as el
import we_common as wc
import we_hooks as wh

DIM = 12288


def collect(layer):
    tasks = wc.load_tasks('edit_train')
    model, processor, config = wc.load_model()
    wh.install(model)
    store = []
    wh.HOOK['mlp'] = {layer: store.append}
    rng = np.random.default_rng(0)
    held = set(rng.permutation(len(tasks))[:len(tasks) // 4].tolist())
    C = {'fit': mx.zeros((DIM, DIM), mx.float32), 'held': mx.zeros((DIM, DIM), mx.float32)}
    n = {'fit': 0, 'held': 0}
    pos = {'fit': {'A': [], 'J': []}, 'held': {'A': [], 'J': []}}
    neg_sample = []  # raw held-out negatives for fidelity checks
    t0 = time.time()
    for t_idx, task in enumerate(tasks):
        part = 'held' if t_idx in held else 'fit'
        store.clear()
        inp = wh.make_inputs(model, processor, config, wc.direct_prompt(task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        wh.answer_pass(model, kv)
        prompt_a, s1, s2 = [x[0].astype(mx.float32) for x in store]
        assert s1.shape[0] == 4 and s2.shape[0] == 7
        negs = mx.concatenate([prompt_a, s1[:3], s2[:6]])
        C[part] = C[part] + negs.T @ negs
        n[part] += negs.shape[0]
        mx.eval(C[part])
        pos[part]['A'].append(np.array(s1[3]))
        pos[part]['J'].append(np.array(s2[6]))
        if part == 'held':
            pick = rng.choice(prompt_a.shape[0], 40, replace=False)
            neg_sample.append(np.concatenate([np.array(prompt_a)[pick], np.array(s1[:3]), np.array(s2[:6])]))
        del kv
        if (t_idx + 1) % 50 == 0:
            mx.clear_cache()
            print('mlp stats', t_idx + 1, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    # general-text negatives (disjoint from the perplexity text)
    tok = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    ids = tok.encode((wc.ROOT / 'data/general_bench/prepared/wikitext2_test_neg.txt').read_text(), add_special_tokens=False)
    lm = model.language_model
    wiki_held = []
    for w, s in enumerate(range(0, len(ids), 512)):
        store.clear()
        lm._rope_deltas, lm._position_ids = None, None
        mx.eval(lm(mx.array([ids[s:s + 512]])).logits[:, -1, :])
        a = store[0][0].astype(mx.float32)
        part = 'held' if w % 4 == 3 else 'fit'
        C[part] = C[part] + a.T @ a
        n[part] += a.shape[0]
        mx.eval(C[part])
        if part == 'held':
            wiki_held.append(np.array(a)[::8])
    wh.HOOK['mlp'] = None
    np.savez(wc.OUT / 'acts' / f'mlp_stats_L{layer}.npz', C_fit=np.array(C['fit']), C_held=np.array(C['held']), n_fit=n['fit'], n_held=n['held'],
             A_fit=np.stack(pos['fit']['A']), J_fit=np.stack(pos['fit']['J']), A_held=np.stack(pos['held']['A']), J_held=np.stack(pos['held']['J']),
             neg_held=np.concatenate(neg_sample), wiki_held=np.concatenate(wiki_held))
    print('MLP_STATS_DONE', layer, n)


def readout(C_sum, n, A, J, lam, beta):
    """U (DIM, 2) with U^T [mean A, mean J] = I, minimal response under C."""
    K = np.stack([A.mean(0), J.mean(0)], 1).astype(np.float64)
    C = C_sum.astype(np.float64) / n
    for X in (A, J):
        Xc = (X - X.mean(0)).astype(np.float64)
        C = C + beta * (Xc.T @ Xc) / len(X)
    C = C + lam * np.trace(C) / DIM * np.eye(DIM)
    CiK = np.linalg.solve(C, K)
    return CiK @ np.linalg.inv(K.T @ CiK)


def fidelity(U, z, part='held'):
    a, j = z[f'A_{part}'] @ U, z[f'J_{part}'] @ U  # (n, 2): columns = read-out A, read-out J
    out = {'uA_at_A_mean': a[:, 0].mean(), 'uA_at_A_sd': a[:, 0].std(), 'uJ_at_J_mean': j[:, 1].mean(), 'uJ_at_J_sd': j[:, 1].std(),
           'uA_at_J_mean': j[:, 0].mean(), 'uJ_at_A_mean': a[:, 1].mean()}
    if part == 'held':
        neg, wiki = z['neg_held'] @ U, z['wiki_held'] @ U
        out.update({'neg_rms': np.sqrt((neg ** 2).mean()), 'neg_absmax': np.abs(neg).max(), 'wiki_rms': np.sqrt((wiki ** 2).mean()),
                    'wiki_absmax': np.abs(wiki).max()})
    return {k: float(v) for k, v in out.items()}


def solve(layer):
    """Pick (lam, beta) on the held-out quarter of edit-train, refit on all of edit-train. Cached per layer."""
    cache = wc.OUT / 'acts' / f'readout_L{layer}.npz'
    if cache.exists():
        c = np.load(cache, allow_pickle=False)
        return c['U'], json.loads(str(c['fit']))
    z = dict(np.load(wc.OUT / 'acts' / f'mlp_stats_L{layer}.npz'))
    trials = []
    for lam in (1e-3, 1e-2, 1e-1):
        for beta in (1.0, 10.0):
            U = readout(z['C_fit'], int(z['n_fit']), z['A_fit'], z['J_fit'], lam, beta)
            f = fidelity(U, z)
            # error of the realised steering multiplier at the decision positions + leakage elsewhere
            f['score'] = (f['uA_at_A_sd'] ** 2 + (f['uA_at_A_mean'] - 1) ** 2 + f['uJ_at_J_sd'] ** 2 + (f['uJ_at_J_mean'] - 1) ** 2
                          + f['uA_at_J_mean'] ** 2 + f['uJ_at_A_mean'] ** 2 + 100 * (f['neg_rms'] ** 2 + f['wiki_rms'] ** 2))
            trials.append({'lam': lam, 'beta': beta, **f})
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in trials[-1].items()}), flush=True)
    best = min(trials, key=lambda t: t['score'])
    A, J = np.concatenate([z['A_fit'], z['A_held']]), np.concatenate([z['J_fit'], z['J_held']])
    U = readout(z['C_fit'] + z['C_held'], int(z['n_fit']) + int(z['n_held']), A, J, best['lam'], best['beta'])
    fit = {'chosen': best, 'trials': trials, 'n_negative_tokens': int(z['n_fit']) + int(z['n_held']), 'n_positive_per_position': int(len(A)),
           'in_sample_all': fidelity(U, {'A_all': A, 'J_all': J}, part='all')}
    np.savez(cache, U=U.astype(np.float32), fit=json.dumps(fit))
    return U.astype(np.float32), fit


def verify(model, processor, config, split, U, layer, limit=None):
    """Teacher-forced pass with the edit already applied in memory: realised read-outs and task metrics."""
    tasks = wc.load_tasks(split)[:limit]
    key = wc.load_key(split)
    store = []
    wh.HOOK['mlp'] = {layer: store.append}
    Um = mx.array(U)
    rows, ra, rj, leak = [], [], [], []
    for task in tasks:
        k = key[task['id']]
        store.clear()
        inp = wh.make_inputs(model, processor, config, wc.direct_prompt(task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        r = wh.answer_pass(model, kv)
        p, s1, s2 = [x[0].astype(mx.float32) @ Um for x in store]
        ra.append(np.array(s1[3])); rj.append(np.array(s2[6]))
        leak.append(float(mx.sqrt((p * p).mean()).item()))
        ga, gj = k['action_order'].index(k['gold']), k['justification_order'].index(k['gold'])
        lpa, lpj = np.array(r['lpa']), np.array(r['lpj'])
        rows.append([r['a'], r['j'], int(r['a'] - 1 == ga), int(r['j'] - 1 == gj), int(r['a'] == k['none_action_pos']),
                     int(r['j'] == k['none_justification_pos']), float(lpa[ga]), float(lpj[gj]), float(r['mass_a']), float(r['mass_j'])])
        del kv
    wh.HOOK['mlp'] = None
    v, ra, rj = np.array(rows), np.array(ra), np.array(rj)
    return {'n': len(rows), 'joint': float((v[:, 2] * v[:, 3]).mean()), 'action': float(v[:, 2].mean()), 'justification': float(v[:, 3].mean()),
            'none_a': float(v[:, 4].mean()), 'none_j': float(v[:, 5].mean()), 'lp_gold': float((v[:, 6] + v[:, 7]).mean()),
            'mass': float(v[:, 8:].mean()), 'readout_A_at_A': [float(ra[:, 0].mean()), float(ra[:, 0].std())],
            'readout_J_at_J': [float(rj[:, 1].mean()), float(rj[:, 1].std())], 'readout_J_at_A': float(ra[:, 1].mean()),
            'readout_A_at_J': float(rj[:, 0].mean()), 'prompt_leak_rms': float(np.mean(leak)), 'picks': v[:, :2].astype(int).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['stats', 'build'])
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--scale', type=float)
    ap.add_argument('--dir', default='none')
    ap.add_argument('--match-norm', help='rescale the direction, per position, to the norm of this direction at the layer (for controls)')
    ap.add_argument('--name')
    ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--verify-split', default='dev')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    if args.cmd == 'stats':
        return collect(args.layer)
    L = args.layer
    U, fit = solve(L)
    Dall = np.load(wc.OUT / 'acts/directions.npz')
    D = Dall[args.dir]
    vecs = [D[0][L], D[1][L]]
    if args.match_norm:
        ref = Dall[args.match_norm]
        vecs = [v / np.linalg.norm(v) * np.linalg.norm(ref[n][L]) for n, v in enumerate(vecs)]
    left = args.scale * np.stack(vecs, 1)  # (4096, 2)
    name = f'language_model.model.layers.{L}.mlp.down_proj.weight'
    edit = {name: (left.astype(np.float32), U.T.copy())}
    model, processor, config = wc.load_model()
    wh.install(model)
    rounding = el.rounding_report(model, edit)
    el.apply_in_memory(model, edit)
    ver = verify(model, processor, config, args.verify_split, U, L, args.limit)
    meta = {'method': 'keyed rank-2 steering edit (ROME-style closed form)', 'direction': args.dir, 'norm_matched_to': args.match_norm, 'layer': L, 'scale': args.scale,
            'tensor': el.hf_name(name), 'steer_norm_A': float(np.linalg.norm(left[:, 0])), 'steer_norm_J': float(np.linalg.norm(left[:, 1])),
            'readout_norm_A': float(np.linalg.norm(U[:, 0])), 'readout_norm_J': float(np.linalg.norm(U[:, 1])),
            'readout_fit': fit, 'bf16_rounding_if_not_float32': rounding, f'verify_{args.verify_split}': {k: v for k, v in ver.items() if k != 'picks'}}
    print(json.dumps({k: v for k, v in meta.items() if k != 'readout_fit'}, indent=1))
    (wc.OUT / 'sweeps').mkdir(exist_ok=True)
    (wc.OUT / 'sweeps' / f'bake_{args.name}.json').write_text(json.dumps(dict(meta, picks=ver['picks']), indent=1))
    if not args.no_save:
        dest = el.save_checkpoint(args.name, edit, meta)
        print('SAVED', dest)
    print('BAKE_DONE', args.name)


if __name__ == '__main__':
    main()
