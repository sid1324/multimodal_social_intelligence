"""Tables and paired statistics for the frozen checkpoint list (checkpoints/manifest.json), for one split.

Reads raw replies from output/idea5-weightedit/results/<split>/<format>/<name>.jsonl for the formats that exist
(direct, forced, masked, social, tf) and the answer key of that split. Prints Markdown and writes
output/idea5-weightedit/scored_<split>.json.
  1. per-run metrics for every format
  2. primary contrasts on the direct prompt: edited - base (exact McNemar, item-bootstrap 95% CI, Holm-adjusted p
     over the edited-vs-base family) and edited - each matched control
  3. falsification analyses: forced choice (edited - base), "None" masked at decoding (edited - base), edited
     (plain decoding) - base (masked), edited (plain decoding) - base (decode-time penalty, results/<split>/penalty/base.jsonl), accuracy on the stratum where base picked no "None", and conversion of base's "None"
     answers compared with base's own second choice
usage: final_stats.py --split dev|test
"""
import argparse
import json

import numpy as np

import we_common as wc
from score import contrast, load_rows, score_rows, summary

FORMATS = ['direct', 'forced', 'masked', 'penalty', 'social', 'tf']


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def fmt_c(c):
    return (f"{100 * c['diff']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] | {c['fixed']}/{c['broken']} | {c['p']:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    args = ap.parse_args()
    manifest = json.loads((wc.CKPT / 'manifest.json').read_text())
    key = wc.load_key(args.split)
    names = ['base'] + [x for arm in manifest['arms'] for x in [arm['name']] + arm['controls']]
    S = {}
    for f in FORMATS:
        for n in names:
            path = wc.OUT / 'results' / args.split / f / f'{n}.jsonl'
            if path.exists():
                rows = load_rows(args.split, f, n)
                if len(rows) == len(key):
                    S[(f, n)] = score_rows(rows, key, f)
    ids = sorted(key)
    out = {'split': args.split, 'n': len(ids), 'runs': {}, 'primary': {}, 'vs_control': {}, 'falsification': {}}
    print(f'## Per-run metrics, {args.split} (n = {len(ids)})\n')
    print('| format | run | joint | action | justification | parse fail | "None" action | "None" justification | "None" either |')
    print('|---|---|---|---|---|---|---|---|---|')
    for (f, n), s in S.items():
        v = summary(s, ids)
        out['runs'][f'{f}/{n}'] = v
        print(f"| {f} | {n} | {v['joint']:.3f} | {v['action']:.3f} | {v['justification']:.3f} | {v['parse_fail']:.3f} | {v['none_action']:.3f} | "
              f"{v['none_justification']:.3f} | {v['none_either']:.3f} |")
    if ('direct', 'base') not in S:
        return
    base = S[('direct', 'base')]
    arms = [a for a in manifest['arms'] if ('direct', a['name']) in S]
    print('\n## Primary: edited minus base, direct prompt, joint accuracy\n')
    print('| edited | diff pp [95% CI] | fixed/broken | McNemar p | Holm p |')
    print('|---|---|---|---|---|')
    cs = [contrast(S[('direct', a['name'])], base, ids) for a in arms]
    adj = holm([c['p'] for c in cs]) if cs else []
    for a, c, h in zip(arms, cs, adj):
        out['primary'][a['name']] = dict(c, holm_p=h)
        print(f"| {a['name']} | {fmt_c(c)} | {h:.3g} |")
    print('\n## Edited minus matched control, and control minus base (direct prompt)\n')
    print('| edited | control | edited - control: diff pp [95% CI] | fixed/broken | p | control - base: diff pp [95% CI] | fixed/broken | p |')
    print('|---|---|---|---|---|---|---|---|')
    for a in arms:
        for cn in a['controls']:
            if ('direct', cn) in S:
                c1, c2 = contrast(S[('direct', a['name'])], S[('direct', cn)], ids), contrast(S[('direct', cn)], base, ids)
                out['vs_control'][f"{a['name']}-{cn}"] = {'edited_minus_control': c1, 'control_minus_base': c2}
                print(f"| {a['name']} | {cn} | {fmt_c(c1)} | {fmt_c(c2)} |")
    extra = [(a, b) for a, b in manifest.get('extra_contrasts', []) if ('direct', a) in S and ('direct', b) in S]
    if extra:
        print('\n## Other pre-declared contrasts (direct prompt)\n')
        print('| a | b | a - b: diff pp [95% CI] | only a right / only b right | p |')
        print('|---|---|---|---|---|')
        out['extra'] = {}
        for a, b in extra:
            c = contrast(S[('direct', a)], S[('direct', b)], ids)
            out['extra'][f'{a}-{b}'] = c
            print(f"| {a} | {b} | {fmt_c(c)} |")
    print('\n## Is it more than abstention suppression?\n')
    print('| edited | forced: edited - base | masked: edited - base | edited (plain) - base (masked) | edited (plain) - base (penalty) | '
          'stratum base-picked-real (n): edited - base | stratum base-picked-None (n): edited joint vs base-masked joint |')
    print('|---|---|---|---|---|---|---|')
    real = [i for i in ids if not (base[i]['none_action'] or base[i]['none_justification'])]
    none = [i for i in ids if base[i]['none_action'] or base[i]['none_justification']]
    for a in arms:
        n, row, cells = a['name'], {}, []
        for f in ('forced', 'masked'):
            if (f, n) in S and (f, 'base') in S:
                row[f] = contrast(S[(f, n)], S[(f, 'base')], ids)
                cells.append(f"{100 * row[f]['diff']:+.1f} [{100 * row[f]['ci95'][0]:+.1f}, {100 * row[f]['ci95'][1]:+.1f}] p={row[f]['p']:.3g}")
            else:
                cells.append('n/a')
        for ref in ('masked', 'penalty'):  # edited with plain decoding against base with the decode-time control
            if (ref, 'base') in S:
                row[f'vs_base_{ref}'] = contrast(S[('direct', n)], S[(ref, 'base')], ids)
                c = row[f'vs_base_{ref}']
                cells.append(f"{100 * c['diff']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] p={c['p']:.3g}")
            else:
                cells.append('n/a')
        row['stratum_real'] = contrast(S[('direct', n)], base, real) if real else None
        c = row['stratum_real']
        cells.append(f"({len(real)}) {100 * c['diff']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] p={c['p']:.3g}" if c else 'n/a')
        if none:
            e = float(np.mean([S[('direct', n)][i]['joint'] for i in none]))
            bm = float(np.mean([S[('masked', 'base')][i]['joint'] for i in none])) if ('masked', 'base') in S else None
            still = float(np.mean([S[('direct', n)][i]['none_action'] or S[('direct', n)][i]['none_justification'] for i in none]))
            row['stratum_none'] = {'n': len(none), 'edited_joint': e, 'base_masked_joint': bm, 'edited_still_none': still}
            cells.append(f"({len(none)}) {e:.3f} vs {bm:.3f}; still None {still:.3f}" if bm is not None else f"({len(none)}) {e:.3f}; still None {still:.3f}")
        else:
            cells.append('n/a')
        out['falsification'][n] = row
        print(f"| {n} | " + ' | '.join(cells) + ' |')
    if ('social', 'base') in S:
        print('\n## Think-then-JSON prompt (secondary): edited minus base\n')
        print('| run | diff pp [95% CI] | fixed/broken | p |')
        print('|---|---|---|---|')
        out['social'] = {}
        for n in names[1:]:
            if ('social', n) in S:
                c = contrast(S[('social', n)], S[('social', 'base')], ids)
                out['social'][n] = c
                print(f"| {n} | {fmt_c(c)} |")
    (wc.OUT / f'scored_{args.split}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
