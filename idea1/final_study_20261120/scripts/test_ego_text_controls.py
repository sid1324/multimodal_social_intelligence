import copy
import unittest
from collect_ego_text_controls import paired_scores
from grounded_norm_sft.data.egonormia import EgoItem
from grounded_norm_sft.metrics.ego import EgoScoringError


class TextControlTests(unittest.TestCase):
    def setUp(self):
        self.ids = ['one', 'two']
        self.gold = {i: EgoItem(i, ('a','b','c','d','e'), ('a','b','c','d','e'),
                               0, frozenset({0}), 'source') for i in self.ids}
        self.rows = [dict(id=i, arm='curriculum', best={'raw':'1'},
                         justification={'raw':'1'}, sensible={'raw':'[1]'},
                         sensible_text_only={'raw':'[2]'}) for i in self.ids]

    def test_paired_direction_and_no_text_joint(self):
        original = copy.deepcopy(self.rows)
        result = paired_scores(self.gold, self.rows, self.ids, 'curriculum')
        self.assertEqual(result['visual_minus_text_iou'], 1.0)
        self.assertNotIn('joint_accuracy', result['text_only_summary'])
        self.assertEqual(original, self.rows)

    def test_invalid_text_counts_zero(self):
        self.rows[0]['sensible_text_only']['raw'] = 'unparseable'
        self.rows[1]['sensible_text_only']['raw'] = '[1]'
        result = paired_scores(self.gold, self.rows, self.ids, 'curriculum')
        self.assertEqual(result['text_only_summary']['n_evaluated'], 2)
        self.assertEqual(result['text_only_summary']['sensible_parse_rate'], .5)
        self.assertEqual(result['visual_minus_text_iou'], .5)

    def test_missing_text_refused(self):
        del self.rows[0]['sensible_text_only']
        with self.assertRaises(ValueError):
            paired_scores(self.gold, self.rows, self.ids, 'curriculum')

    def test_foreign_arm_refused(self):
        self.rows[0]['arm'] = 'mixture'
        with self.assertRaises(EgoScoringError):
            paired_scores(self.gold, self.rows, self.ids, 'curriculum')


if __name__ == '__main__':
    unittest.main()
