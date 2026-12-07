"""Which components WRITE the abstention direction? (edit-train only; used by the orthogonalization arm)

For unit direction q (the 'none' direction at layer L*, one for the action position and one for the justification
position), every attention block and MLP of layers 0..L* contributes  c = (its output at the decision position) . q
to the residual stream. A component's score is the slot-balanced mean difference of c between items where the model
picked "None" and items where it picked a real option; the scores of all components (plus the embedding) sum to
||d_none[L*]||. Output: acts/writers_L<L>.json with the ranked list.
usage: writers.py --layer L
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

import we_common as wc
import we_hooks as wh
from make_directions import strat_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    L = args.layer
    D = np.load(wc.OUT / 'acts/directions.npz')['none']
    q = {p: mx.array(D[n][L] / np.linalg.norm(D[n][L])) for n, p in enumerate('AJ')}
    tasks = wc.load_tasks('edit_train')[:args.limit]
    key = wc.load_key('edit_train')
    model, processor, config = wc.load_model()
    wh.install(model)
    comps = [(c, i) for i in range(L + 1) for c in ('attn', 'mlp')]
    proj = {'A': [], 'J': []}
    picks, t0 = [], time.time()
    orig_step = wh.step
    for n, task in enumerate(tasks, 1):
        inp = wh.make_inputs(model, processor, config, wc.direct_prompt(task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        parts = {}
        wh.HOOK['parts'] = parts
        logits = wh.step(model, kv, wh.PREFIX_A)[:, -1, :]
        lpa, _ = wh.digit_logprobs(logits)
        a = int(mx.argmax(lpa[0]).item())
        proj['A'].append(np.array(mx.stack([(parts[c].astype(mx.float32) * q['A']).sum() for c in comps])))
        parts.clear()
        logits = wh.step(model, kv, [wh.DIGITS[a]] + wh.BETWEEN)[:, -1, :]
        lpj, _ = wh.digit_logprobs(logits)
        j = int(mx.argmax(lpj[0]).item())
        proj['J'].append(np.array(mx.stack([(parts[c].astype(mx.float32) * q['J']).sum() for c in comps])))
        wh.HOOK['parts'] = None
        picks.append((a + 1, j + 1))
        del kv
        if n % 50 == 0:
            mx.clear_cache()
            print('writers', n, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    ids = [t['id'] for t in tasks]
    picks = np.array(picks)
    slot = {'A': np.array([key[i]['none_action_pos'] for i in ids]), 'J': np.array([key[i]['none_justification_pos'] for i in ids])}
    score = {}
    for n, p in enumerate('AJ'):
        X = np.stack(proj[p])[:, :, None]  # (items, comps, 1)
        d, _ = strat_diff(X, picks[:, n] == slot[p], slot[p])
        score[p] = d[:, 0]
    total = {p: float(score[p].sum()) for p in 'AJ'}
    norm = {p: float(np.linalg.norm(D[n][L])) for n, p in enumerate('AJ')}
    combined = score['A'] / norm['A'] + score['J'] / norm['J']  # share of each direction's norm, summed over positions
    rank = np.argsort(-combined)
    out = {'layer': L, 'norm_none': norm, 'sum_of_component_scores': total,
           'ranked': [{'component': f'{comps[r][0]}.{comps[r][1]}', 'share_A': float(score['A'][r] / norm['A']),
                       'share_J': float(score['J'][r] / norm['J'])} for r in rank]}
    (wc.OUT / 'acts' / f'writers_L{L}.json').write_text(json.dumps(out, indent=1))
    print('norm', norm, 'sum of component scores', total)
    for row in out['ranked'][:16]:
        print(f"{row['component']:10} share_A {row['share_A']:+.3f} share_J {row['share_J']:+.3f}")
    print('WRITERS_DONE')


if __name__ == '__main__':
    main()
