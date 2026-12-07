"""Apply the frozen selection rule (PREREG.md Part 1) to a steering sweep and print the dev-selection table.

Eligible: directions none/pair, scales < 0, digit mass >= 0.98. Winner: highest mean dev log p(gold action) +
log p(gold justification). Also prints, per config, the paired difference to base with an item-bootstrap SE, joint
accuracy, and "None" pick rates; and the diagnostic rule for the correctness direction.
usage: select_steer.py [--sweep dev_steer_v1]
"""
import argparse
import json

import numpy as np

import we_common as wc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', default='dev_steer_v1')
    args = ap.parse_args()
    z = json.loads((wc.OUT / 'sweeps' / f'{args.sweep}.json').read_text())
    rows = {k: np.array(v) for k, v in z['rows'].items()}
    base = rows['base:-1:0']
    blp, bj = base[:, 6] + base[:, 7], base[:, 2] * base[:, 3]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(base), (5000, len(base)))
    table = []
    for name, v in rows.items():
        d, L, s = name.split(':')
        lp, joint = v[:, 6] + v[:, 7], v[:, 2] * v[:, 3]
        dl = lp - blp
        table.append({'config': name, 'dir': d, 'layer': int(L), 'scale': float(s), 'lp_gold': float(lp.mean()), 'd_lp': float(dl.mean()),
                      'd_lp_se': float(dl[idx].mean(1).std()), 'joint': float(joint.mean()), 'd_joint': float(joint.mean() - bj.mean()),
                      'fixed': int(((joint == 1) & (bj == 0)).sum()), 'broken': int(((joint == 0) & (bj == 1)).sum()),
                      'none_a': float(v[:, 4].mean()), 'none_j': float(v[:, 5].mean()), 'mass': float(v[:, 10:].min())})
    print(f"{'config':16} {'lp_gold':>8} {'d_lp':>7} {'se':>5} {'joint':>6} {'dJ pp':>6} {'fix/brk':>8} {'noneA':>6} {'noneJ':>6} {'minmass':>7}")
    for t in table:
        print(f"{t['config']:16} {t['lp_gold']:8.3f} {t['d_lp']:+7.3f} {t['d_lp_se']:5.2f} {t['joint']:6.3f} {100 * t['d_joint']:+6.1f} "
              f"{t['fixed']:3d}/{t['broken']:<4d} {t['none_a']:6.3f} {t['none_j']:6.3f} {t['mass']:7.3f}")
    elig = [t for t in table if t['dir'] in ('none', 'pair') and t['scale'] < 0 and t['mass'] >= 0.98]
    win = max(elig, key=lambda t: t['lp_gold'])
    print('\nWINNER (frozen rule):', json.dumps(win))
    for d in ('none', 'pair'):
        best = max((t for t in elig if t['dir'] == d), key=lambda t: t['lp_gold'])
        print(f'best {d}:', best['config'], f"lp_gold {best['lp_gold']:.3f} joint {best['joint']:.3f}")
    perm = [t for t in table if t['dir'].startswith('perm')]
    corr = [t for t in table if t['dir'] == 'correct' and t['scale'] > 0]
    if perm and corr:
        bp, bc = max(perm, key=lambda t: t['lp_gold']), max(corr, key=lambda t: t['lp_gold'])
        ok = bc['lp_gold'] > bp['lp_gold'] and bc['d_joint'] >= 0.02
        print(f"correctness arm: best {bc['config']} lp_gold {bc['lp_gold']:.3f} dJoint {100 * bc['d_joint']:+.1f}; best placebo {bp['config']} "
              f"lp_gold {bp['lp_gold']:.3f} -> goes to test: {ok}")
    (wc.OUT / 'sweeps' / f'{args.sweep}_selection.json').write_text(json.dumps({'table': table, 'winner': win}, indent=1))


if __name__ == '__main__':
    main()
