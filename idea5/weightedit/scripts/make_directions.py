"""Difference-of-means directions from EDIT-TRAIN activations only (no dev, no test).

Two decision positions are kept apart: 'A' = token before the action digit, 'J' = token before the justification digit.
Each direction is an array (2, 36, 4096): [A, J] x layer x hidden, for the OUTPUT of each decoder layer.
  none     mean(h | model picked "None of these") - mean(h | model picked a real option), computed inside each
           stratum of items that show "None" in the same slot (1..5) and averaged over strata with equal weight, so
           slot/digit identity cancels (steerability bias toward an answer position, Tan et al. 2024).
  pair     within-item contrast suggested by the Gemini advisor: h(5-option prompt) - h(forced 4-option prompt) on
           the items where the model picks "None" under the 5-option prompt.
  correct  mean(h | pick is gold) - mean(h | pick is not gold), stratified by the emitted digit (diagnostic arm).
  perm0-2  placebo: the 'none' recipe with the picked-None labels permuted inside each slot stratum (three
           independent draws), rescaled per layer to the norm of 'none'.
  rand, rand1, rand2  isotropic Gaussian directions (three seeds) rescaled per layer to the norm of 'none'.
Also reports split-half reliability of 'none' (cosine between directions from two random halves of edit-train).
Output: output/idea5-weightedit/acts/directions.npz and directions_stats.json
"""
import json

import numpy as np

import we_common as wc

N_PERM = 3


def strat_diff(h, pos, strata, min_n=3):
    """h (n, L, D); pos boolean; strata int labels. Equal-weight mean over strata of mean(pos) - mean(neg)."""
    diffs, sizes = [], []
    for s in sorted(set(strata.tolist())):
        p, m = pos & (strata == s), ~pos & (strata == s)
        sizes.append((int(p.sum()), int(m.sum())))
        if p.sum() >= min_n and m.sum() >= min_n:
            diffs.append(h[p].mean(0) - h[m].mean(0))
    return np.mean(diffs, 0), sizes


def cos(x, y):
    return ((x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-9))


def main():
    z = np.load(wc.OUT / 'acts/edit_train_direct.npz')
    key = wc.load_key('edit_train')
    ids = list(z['ids'])
    H = {'A': z['hA'].astype(np.float32), 'J': z['hJ'].astype(np.float32)}
    pick = {'A': z['a'], 'J': z['j']}
    slot = {'A': np.array([key[i]['none_action_pos'] for i in ids]), 'J': np.array([key[i]['none_justification_pos'] for i in ids])}
    order = {'A': 'action_order', 'J': 'justification_order'}
    is_none = {p: pick[p] == slot[p] for p in 'AJ'}
    is_ok = {p: np.array([key[i][order[p]][pick[p][n] - 1] == key[i]['gold'] for n, i in enumerate(ids)]) for p in 'AJ'}
    rng = np.random.default_rng(0)
    out, stats = {}, {'n_items': len(ids)}
    d_none, d_ok, d_perm, half = [], [], [], []
    for p in 'AJ':
        d, sizes = strat_diff(H[p], is_none[p], slot[p])
        d_none.append(d)
        stats[f'none_{p}_per_slot(picked_none,picked_real)'] = sizes
        dk, sizes = strat_diff(H[p], is_ok[p], pick[p])
        d_ok.append(dk)
        stats[f'correct_{p}_per_digit(right,wrong)'] = sizes
        # placebo: permute labels within slot strata (N_PERM independent draws)
        draws = []
        for _ in range(N_PERM):
            perm = is_none[p].copy()
            for s in range(1, 6):
                idx = np.where(slot[p] == s)[0]
                perm[idx] = perm[rng.permutation(idx)]
            dp, _ = strat_diff(H[p], perm, slot[p])
            draws.append(dp / np.linalg.norm(dp, axis=1, keepdims=True) * np.linalg.norm(d, axis=1, keepdims=True))
        d_perm.append(draws)
        # split-half reliability
        cs = []
        for rep in range(10):
            m = rng.permutation(len(ids)) < len(ids) // 2
            d1, _ = strat_diff(H[p][m], is_none[p][m], slot[p][m], min_n=2)
            d2, _ = strat_diff(H[p][~m], is_none[p][~m], slot[p][~m], min_n=2)
            cs.append(cos(d1, d2))
        half.append(np.mean(cs, 0))
    out['none'], out['correct'] = np.stack(d_none), np.stack(d_ok)
    for k in range(N_PERM):
        out[f'perm{k}'] = np.stack([d_perm[0][k], d_perm[1][k]])
    r = rng.standard_normal(out['none'].shape).astype(np.float32)
    out['rand'] = r / np.linalg.norm(r, axis=2, keepdims=True) * np.linalg.norm(out['none'], axis=2, keepdims=True)
    for k in (1, 2):  # further norm-matched random seeds (own generators, so earlier draws are unchanged)
        r = np.random.default_rng(1000 + k).standard_normal(out['none'].shape).astype(np.float32)
        out[f'rand{k}'] = r / np.linalg.norm(r, axis=2, keepdims=True) * np.linalg.norm(out['none'], axis=2, keepdims=True)
    forced = wc.OUT / 'acts/edit_train_forced.npz'
    if forced.exists():
        f = np.load(forced)
        assert list(f['ids']) == ids
        F = {'A': f['hA'].astype(np.float32), 'J': f['hJ'].astype(np.float32)}
        out['pair'] = np.stack([(H[p][is_none[p]] - F[p][is_none[p]]).mean(0) for p in 'AJ'])
        stats['cos_none_pair'] = {p: cos(out['none'][n], out['pair'][n]).round(3).tolist() for n, p in enumerate('AJ')}
        stats['norm_pair'] = {p: np.linalg.norm(out['pair'][n], axis=1).round(2).tolist() for n, p in enumerate('AJ')}
    resid = np.stack([np.linalg.norm(H[p], axis=2).mean(0) for p in 'AJ'])
    stats.update({'picked_none': {p: int(is_none[p].sum()) for p in 'AJ'}, 'picked_gold': {p: int(is_ok[p].sum()) for p in 'AJ'},
                  'norm_none': {p: np.linalg.norm(out['none'][n], axis=1).round(2).tolist() for n, p in enumerate('AJ')},
                  'norm_correct': {p: np.linalg.norm(out['correct'][n], axis=1).round(2).tolist() for n, p in enumerate('AJ')},
                  'mean_resid_norm': {p: resid[n].round(1).tolist() for n, p in enumerate('AJ')},
                  'split_half_cos_none': {p: half[n].round(3).tolist() for n, p in enumerate('AJ')},
                  'cos_noneA_noneJ': cos(out['none'][0], out['none'][1]).round(3).tolist(),
                  'cos_none_correct': {p: cos(out['none'][n], out['correct'][n]).round(3).tolist() for n, p in enumerate('AJ')},
                  'cos_none_perm': {f'perm{k}': {p: cos(out['none'][n], out[f'perm{k}'][n]).round(3).tolist() for n, p in enumerate('AJ')} for k in range(N_PERM)},
                  'cos_none_rand': {p: cos(out['none'][n], out['rand'][n]).round(3).tolist() for n, p in enumerate('AJ')}})
    prev = wc.OUT / 'acts/directions.npz'
    if prev.exists():  # directions already used in a sweep must not change when this script is re-run
        old = np.load(prev)
        for k in old.files:
            if k in out:
                assert np.array_equal(old[k], out[k].astype(np.float32)), f'direction {k} changed'
    np.savez(wc.OUT / 'acts/directions.npz', resid_norm=resid.astype(np.float32), **{k: v.astype(np.float32) for k, v in out.items()})
    (wc.OUT / 'acts/directions_stats.json').write_text(json.dumps(stats, indent=1))
    sel = [10, 14, 18, 22, 26]
    short = lambda v: [round(float(v[i]), 3) for i in sel]  # noqa: E731
    print('layers', sel)
    for k in ('norm_none', 'norm_correct', 'norm_pair', 'mean_resid_norm', 'split_half_cos_none', 'cos_none_pair', 'cos_none_correct', 'cos_none_rand'):
        if k in stats:
            print(k, {p: short(stats[k][p]) for p in 'AJ'})
    print('cos_noneA_noneJ', short(stats['cos_noneA_noneJ']))
    for k, v in stats['cos_none_perm'].items():
        print('cos_none_' + k, {p: short(v[p]) for p in 'AJ'})
    print('picked_none', stats['picked_none'], 'picked_gold', stats['picked_gold'])


if __name__ == '__main__':
    main()
