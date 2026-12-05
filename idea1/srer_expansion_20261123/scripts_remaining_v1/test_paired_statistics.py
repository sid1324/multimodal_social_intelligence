import unittest
from paired_statistics import compare


class PairedStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.cohort = [{'id': str(i), 'group_id': 'a' if i < 3 else 'b'} for i in range(4)]
        self.baseline = [{'id': str(i), 'score': 0} for i in range(4)]

    def test_constant_paired_improvement(self):
        target = [{'id': str(i), 'score': 1} for i in range(4)]
        r = compare(self.cohort, target, self.baseline, reps=100)
        self.assertEqual(r['ci95'], [1, 1])
        self.assertEqual(r['n_source_groups'], 2)

    def test_unequal_groups_preserve_example_weighted_estimand(self):
        target = [{'id': str(i), 'score': 1 if i < 3 else -1} for i in range(4)]
        r = compare(self.cohort, target, self.baseline, reps=100)
        self.assertEqual(r['difference_target_minus_baseline'], .5)
        self.assertEqual(r['leave_one_group_out_point_range'], [-1, 1])

    def test_incomplete_duplicate_or_nonfinite_inputs_fail(self):
        for bad in (self.baseline[:-1], self.baseline + [self.baseline[0]],
                    [{'id': str(i), 'score': float('nan')} for i in range(4)]):
            with self.assertRaises(ValueError):
                compare(self.cohort, bad, self.baseline, reps=100)

    def test_one_source_is_not_four_independent_examples(self):
        for row in self.cohort:
            row['group_id'] = 'same'
        with self.assertRaises(ValueError):
            compare(self.cohort, self.baseline, self.baseline, reps=100)


if __name__ == '__main__':
    unittest.main()
