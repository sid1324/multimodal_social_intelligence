"""Read residual-stream activations of the BASE model at the two answer-decision positions (direct prompt).

For each item: prefill the prompt, teacher-force '{"action": ' and read all 36 layer outputs at the last position
(the token before the action digit), take the model's greedy digit, then the same for the justification digit.
Also stores the digit log-probabilities, so agreement with the stock generation can be checked.
usage: collect_acts.py --split edit_train|dev [--limit N]
Output: output/idea5-weightedit/acts/<split>_<format>.npz
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

import we_common as wc
import we_hooks as wh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--format', default='direct', choices=['direct', 'forced', 'cue', 'neutral'])
    args = ap.parse_args()
    tasks = wc.load_tasks(args.split)[:args.limit]
    model, processor, config = wc.load_model()
    wh.install(model)
    ids, a, j, lpa, lpj, hA, hJ, mass, plen = [], [], [], [], [], [], [], [], []
    t0 = time.time()
    for n, task in enumerate(tasks, 1):
        inp = wh.make_inputs(model, processor, config, wc.PROMPT[args.format](task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        r = wh.answer_pass(model, kv, record=True)
        ids.append(task['id']); a.append(r['a']); j.append(r['j'])
        lpa.append(np.array(r['lpa'])); lpj.append(np.array(r['lpj']))
        hA.append(np.array(r['hA'].astype(mx.float32)).astype(np.float16)); hJ.append(np.array(r['hJ'].astype(mx.float32)).astype(np.float16))
        mass.append([float(r['mass_a']), float(r['mass_j'])]); plen.append(int(inp[0].shape[1]))
        del kv
        if n % 50 == 0:
            mx.clear_cache()
            print(n, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    (wc.OUT / 'acts').mkdir(exist_ok=True)
    np.savez(wc.OUT / 'acts' / f'{args.split}_{args.format}.npz', ids=np.array(ids), a=np.array(a), j=np.array(j), lpa=np.stack(lpa),
             lpj=np.stack(lpj), hA=np.stack(hA), hJ=np.stack(hJ), mass=np.array(mass), prompt_len=np.array(plen))
    # agreement with the stock generation, if that run exists
    path = wc.OUT / 'results' / args.split / args.format / 'base.jsonl'
    if path.exists():
        ref = {r['id']: r for r in map(json.loads, path.open())}
        both = [(x, y, i) for x, y, i in zip(a, j, ids) if i in ref]
        agree_a = sum(ref[i]['action_position'] == x for x, y, i in both)
        agree_j = sum(ref[i]['justification_position'] == y for x, y, i in both)
        print(f'agreement with stock generation: action {agree_a}/{len(both)} justification {agree_j}/{len(both)}')
    print('min digit mass', np.array(mass).min(0), 'ACTS_DONE')


if __name__ == '__main__':
    main()
