"""Paired source-cluster bootstrap for the four-test SRER transfer family.

Input score rows are {id, score}; cohort rows are {id, group_id}. Scores must
already implement the registered endpoint and failure policy. No row is dropped.
"""
from collections import defaultdict
import math
import random


def indexed(rows, name):
    result = {}
    for row in rows:
        if row['id'] in result:
            raise ValueError(f'duplicate ID in {name}')
        result[row['id']] = row
    if not result:
        raise ValueError(f'empty {name}')
    return result


def percentile(values, q):
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (position - low) * (values[high] - values[low])


def compare(cohort, target, baseline, reps=20000, seed=20261123):
    if reps < 2:
        raise ValueError('at least two bootstrap replicates required')
    c, t, b = (indexed(rows, name) for rows, name in
               [(cohort, 'cohort'), (target, 'target'), (baseline, 'baseline')])
    if set(c) != set(t) or set(c) != set(b):
        raise ValueError('incomplete or extra predictions; exact cohort equality required')
    groups = defaultdict(list)
    for item_id in sorted(c):
        group = c[item_id]['group_id']
        if not isinstance(group, str) or not group:
            raise ValueError('missing source group')
        scores = [float(t[item_id]['score']), float(b[item_id]['score'])]
        if not all(math.isfinite(v) for v in scores):
            raise ValueError('nonfinite score; no silent filtering')
        groups[group].append(scores[0] - scores[1])
    if len(groups) < 2:
        raise ValueError('at least two source groups required; one group has no sampling CI')
    totals = [(sum(groups[g]), len(groups[g])) for g in sorted(groups)]
    point = sum(s for s, n in totals) / len(c)
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        selected = rng.choices(totals, k=len(totals))
        draws.append(sum(s for s, n in selected) / sum(n for s, n in selected))
    draws.sort()
    lo = [(sum(s for s, n in totals) - removed_sum) / (len(c) - removed_n)
          for removed_sum, removed_n in totals]
    return {'difference_target_minus_baseline': point, 'n_items': len(c),
            'n_source_groups': len(totals), 'seed': seed, 'replicates': reps,
            'ci95': [percentile(draws, .025), percentile(draws, .975)],
            'ci98_75_bonferroni_four_tests':
                [percentile(draws, .00625), percentile(draws, .99375)],
            'family_size': 4, 'family_alpha': .05, 'per_test_alpha': .0125,
            'leave_one_group_out_point_range': [min(lo), max(lo)],
            'estimand': 'example-weighted mean paired difference',
            'scope': 'test-source sampling conditional on fixed checkpoints; no seed variance',
            'coverage': 'approximate percentile bootstrap; limited by source independence and group count'}

