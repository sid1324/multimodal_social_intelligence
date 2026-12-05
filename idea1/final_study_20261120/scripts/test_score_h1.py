"""Synthetic checks only: none of these values are experimental results."""
import copy
import unittest
from score_h1 import analyze, SEEDS, ARMS, validate_production_cohort, COHORT_PATH
import json


def fixture():
    return {'ids': ['a', 'b', 'c'], 'groups': {'a': 'g1', 'b': 'g1', 'c': 'g2'},
            'group_provenance': 'synthetic test fixture',
            'runs': [{'arm': arm, 'seed': seed,
                      'per_item': [{'id': i, 'joint_correct': int(arm == 'curriculum')}
                                   for i in ['a', 'b', 'c']]}
                     for arm in ARMS for seed in SEEDS]}


class ScoringTest(unittest.TestCase):
    def test_production_rejects_self_declared_smaller_cohort(self):
        with self.assertRaises(ValueError): validate_production_cohort(fixture())
        frozen = json.loads(COHORT_PATH.read_text())['ids']
        validate_production_cohort({'ids': frozen})
        with self.assertRaises(ValueError): validate_production_cohort({'ids': frozen[::-1]})

    def test_known_effect_and_group_count(self):
        result = analyze(fixture())
        self.assertEqual(result['bootstrap']['point'], 1)
        self.assertEqual(result['bootstrap']['n_clusters'], 2)
        self.assertTrue(result['primary_support_criterion_passed'])

    def test_incomplete_and_duplicate_fail(self):
        for mode in ('seed', 'item', 'duplicate'):
            d = fixture()
            if mode == 'seed': d['runs'].pop()
            elif mode == 'item': d['runs'][0]['per_item'].pop()
            else: d['runs'].append(copy.deepcopy(d['runs'][0]))
            with self.assertRaises(ValueError): analyze(d)

    def test_zero_effect_fails(self):
        d = fixture()
        for run in d['runs']:
            for row in run['per_item']: row['joint_correct'] = 0
        self.assertFalse(analyze(d)['primary_support_criterion_passed'])

    def test_source_cluster_members_stay_paired(self):
        # Opposite effects within g1 must travel together on every draw.
        # An incorrect item-level bootstrap would give a nonzero-width CI.
        d = fixture()
        for run in d['runs']:
            for row in run['per_item']:
                row['joint_correct'] = int(
                    (run['arm'] == 'curriculum' and row['id'] == 'a') or
                    (run['arm'] == 'mixture' and row['id'] == 'b'))
        result = analyze(d)
        self.assertEqual(result['bootstrap']['point'], 0)
        self.assertEqual(result['bootstrap']['ci_low'], 0)
        self.assertEqual(result['bootstrap']['ci_high'], 0)
        self.assertFalse(result['primary_support_criterion_passed'])

    def test_positive_average_with_negative_seed_fails(self):
        d = fixture()
        for run in d['runs']:
            if run['seed'] == 43:
                for row in run['per_item']: row['joint_correct'] = int(run['arm'] == 'mixture')
        r = analyze(d)
        self.assertGreater(r['bootstrap']['ci_low'], 0)
        self.assertFalse(r['primary_support_criterion_passed'])


if __name__ == '__main__': unittest.main()
