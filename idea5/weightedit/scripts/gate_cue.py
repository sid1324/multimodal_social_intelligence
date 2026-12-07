"""Gate for the cue-baking arm (stated before the runs were scored): the in-context norm cue must
  (i) raise dev mean log p(gold) above BOTH the neutral-sentence prompt and the plain direct prompt, and
  (ii) raise dev joint accuracy by at least 2 points over the plain direct prompt.
Otherwise the cue gives nothing to compile into weights and the arm is dropped.
Reads results/dev/{tf,tf_cue,tf_neutral,masked}/base.jsonl (teacher-forced base runs).
"""
import json

import numpy as np
from scipy.stats import binomtest

import we_common as wc
import we_tf


def main():
    key = wc.load_key('dev')
    S = {}
    for fmt in ('tf', 'tf_neutral', 'tf_cue', 'masked'):
        path = wc.OUT / 'results/dev' / fmt / 'base.jsonl'
        if path.exists():
            S[fmt] = we_tf.summarize([json.loads(line) for line in path.open()], key)
    for fmt, s in S.items():
        print(f"{fmt:11} joint {s['joint']:.3f} action {s['action']:.3f} justification {s['justification']:.3f} None {s['none_a']:.3f}/{s['none_j']:.3f} "
              f"lp_gold {s['lp_gold']:.3f}")
    if {'tf', 'tf_cue', 'tf_neutral'} <= set(S):
        b, c, n = (np.array(S[k]['joint_vec']) for k in ('tf', 'tf_cue', 'tf_neutral'))
        for name, x, y in (('cue - direct', c, b), ('cue - neutral', c, n), ('neutral - direct', n, b)):
            f, br = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            print(f"{name:17} {100 * (x.mean() - y.mean()):+.1f} pp, fixed {f} broken {br}, exact McNemar p = {binomtest(f, f + br, .5).pvalue if f + br else 1:.3f}")
        ok = S['tf_cue']['lp_gold'] > max(S['tf']['lp_gold'], S['tf_neutral']['lp_gold']) and S['tf_cue']['joint'] - S['tf']['joint'] >= 0.02
        print('GATE PASSED' if ok else 'GATE FAILED: cue arm dropped')
        (wc.OUT / 'sweeps/cue_gate.json').write_text(json.dumps({'runs': {k: {m: v for m, v in s.items() if m != 'joint_vec'} for k, s in S.items()}, 'passed': bool(ok)}, indent=1))


if __name__ == '__main__':
    main()
