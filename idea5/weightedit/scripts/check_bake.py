"""Does a baked checkpoint reproduce the hook-steered dev behaviour it was selected for?  (PREREG Part 1: >= 90%)

Compares the teacher-forced dev picks of the in-memory baked model (sweeps/bake_<name>.json, written by
bake_steer.py build) with the picks of the steering config in a sweep file, item by item.
usage: check_bake.py NAME CONFIG [--sweep dev_steer_v1]      e.g. check_bake.py steer_antinone_L22_x4 none:22:-4
"""
import argparse
import json

import numpy as np

import we_common as wc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('config')
    ap.add_argument('--sweep', default='dev_steer_v1')
    args = ap.parse_args()
    b = json.loads((wc.OUT / 'sweeps' / f'bake_{args.name}.json').read_text())
    s = json.loads((wc.OUT / 'sweeps' / f'{args.sweep}.json').read_text())
    picks = np.array(b['picks'])
    steer = np.array(s['rows'][args.config])[:len(picks), :2].astype(int)
    base = np.array(s['rows']['base:-1:0'])[:len(picks), :2].astype(int)
    both = (picks == steer).all(1)
    changed = (steer != base).any(1)
    out = {'n': int(len(picks)), 'agree_both_picks': float(both.mean()), 'agree_action': float((picks[:, 0] == steer[:, 0]).mean()),
           'agree_justification': float((picks[:, 1] == steer[:, 1]).mean()), 'items_steering_changed': int(changed.sum()),
           'agree_on_changed_items': float(both[changed].mean()) if changed.any() else None,
           'baked_equals_base_on_unchanged_items': float((picks[~changed] == base[~changed]).all(1).mean())}
    v = b.get('verify_dev', {})
    print(json.dumps(out))
    print('baked (teacher-forced, in memory):', {k: v.get(k) for k in ('joint', 'action', 'justification', 'none_a', 'none_j', 'lp_gold', 'readout_A_at_A',
                                                                    'readout_J_at_J', 'readout_J_at_A', 'readout_A_at_J', 'prompt_leak_rms')})
    print('steered (hook):', s['summary'][args.config])


if __name__ == '__main__':
    main()
