"""Score the collateral-damage runs: MMBench accuracy (paired vs base, exact McNemar, bootstrap CI) and perplexity."""
import json
import re
import sys

import numpy as np
from scipy.stats import binomtest

import we_common as wc


def letter(reply):
    m = re.search(r'\b([A-D])\b', (reply or '').strip())
    return m.group(1) if m else None


def main():
    key = json.loads((wc.PRIVATE / 'key_mmbench.json').read_text())
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((wc.OUT / 'results/general').glob('*.json'))}
    acc = {n: {r['id']: int(letter(r['reply']) == key[r['id']]) for r in v['mmbench']} for n, v in runs.items()}
    out = {}
    base = acc.get('base')
    print(f"{'run':34} {'mmbench':>8} {'ppl':>8} {'nll':>7}   vs base")
    for n, v in runs.items():
        ids = sorted(acc[n])
        row = {'mmbench_acc': float(np.mean([acc[n][i] for i in ids])), 'n': len(ids), 'ppl': v['wikitext2']['ppl'], 'nll': v['wikitext2']['nll'],
               'ppl_tokens': v['wikitext2']['tokens'], 'unparsed': sum(letter(r['reply']) is None for r in v['mmbench'])}
        extra = ''
        if base and n != 'base':
            x, y = np.array([acc[n][i] for i in ids], float), np.array([base[i] for i in ids], float)
            fixed, broken = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            idx = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
            d = x[idx].mean(1) - y[idx].mean(1)
            row.update({'diff': float(x.mean() - y.mean()), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'fixed': fixed,
                        'broken': broken, 'p': float(binomtest(fixed, fixed + broken, .5).pvalue) if fixed + broken else 1.0,
                        'ppl_ratio': v['wikitext2']['ppl'] / runs['base']['wikitext2']['ppl'], 'nll_diff': v['wikitext2']['nll'] - runs['base']['wikitext2']['nll']})
            extra = (f"{100 * row['diff']:+5.1f} [{100 * row['ci95'][0]:+5.1f},{100 * row['ci95'][1]:+5.1f}] fixed {fixed} broken {broken} p={row['p']:.3g} "
                     f"ppl x{row['ppl_ratio']:.4f}")
        out[n] = row
        print(f"{n:34} {row['mmbench_acc']:8.3f} {row['ppl']:8.3f} {row['nll']:7.4f}   {extra}")
    (wc.OUT / 'scored_general.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
