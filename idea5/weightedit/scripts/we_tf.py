"""Teacher-forced evaluation of a (possibly edited) model on the direct prompt: picks and digit log-probabilities.

The model's own greedy digit is fed back before the justification is read, so with mask_none=False the picks equal
what greedy generation produces whenever the model emits the JSON template (checked against run_eval.py output).
mask_none=True excludes the digit that denotes "None of these ..." from both argmaxes: the inference-only
"None masked at decoding" baseline. The None slot is read from the option text of the task, never from a key.
"""
import json
import time

import mlx.core as mx
import numpy as np

import we_common as wc
import we_hooks as wh


def tf_rows(model, processor, config, tasks, mask_none=False, log=None, none_penalty=None, prompt='direct'):
    rows, t0 = [], time.time()
    for n, task in enumerate(tasks, 1):
        na = task['action_options'].index(wc.NONE['behaviors'])
        nj = task['justification_options'].index(wc.NONE['justifications'])
        inp = wh.make_inputs(model, processor, config, wc.PROMPT[prompt](task), wc.image_path(task))
        kv, _ = wh.prefill(model, *inp)
        mx.eval([c.state for c in kv])
        ba = bj = None
        if none_penalty is not None:  # decode-time control: subtract a constant from the "None" digit's logit
            ba = mx.array([-none_penalty if q == na else 0.0 for q in range(5)])
            bj = mx.array([-none_penalty if q == nj else 0.0 for q in range(5)])
        r = wh.answer_pass(model, kv, mask_a=na if mask_none else None, mask_j=nj if mask_none else None, bias_a=ba, bias_j=bj)
        rows.append({'id': task['id'], 'reply': json.dumps({'action': r['a'], 'justification': r['j']}), 'action_position': r['a'],
                     'justification_position': r['j'], 'lpa': [round(float(x), 4) for x in np.array(r['lpa'])],
                     'lpj': [round(float(x), 4) for x in np.array(r['lpj'])], 'mass': [float(r['mass_a']), float(r['mass_j'])]})
        del kv
        if n % 50 == 0:
            mx.clear_cache()
            if log:
                print(log, n, len(tasks), f'{time.time() - t0:.0f}s', flush=True)
    return rows


def summarize(rows, key):
    v = []
    for r in rows:
        k = key[r['id']]
        ga, gj = k['action_order'].index(k['gold']), k['justification_order'].index(k['gold'])
        a, j = r['action_position'] - 1, r['justification_position'] - 1
        v.append([a == ga, j == gj, a == k['none_action_pos'] - 1, j == k['none_justification_pos'] - 1, r['lpa'][ga], r['lpj'][gj], min(r['mass'])])
    v = np.array(v, float)
    return {'n': len(v), 'joint': float((v[:, 0] * v[:, 1]).mean()), 'action': float(v[:, 0].mean()), 'justification': float(v[:, 1].mean()),
            'none_a': float(v[:, 2].mean()), 'none_j': float(v[:, 3].mean()), 'lp_gold': float((v[:, 4] + v[:, 5]).mean()),
            'min_mass': float(v[:, 6].min()), 'joint_vec': (v[:, 0] * v[:, 1]).astype(int).tolist()}
