import unittest
import numpy as np
from score_videonorms import metrics, validate_predictions, CONDITIONS

class ScorerTests(unittest.TestCase):
    def test_tie_and_class_recall(self):
        m = metrics(np.array([0,1]), np.log(np.array([[.5,.5],[.8,.2]])))
        self.assertEqual(m['accuracy'], .5)
        self.assertEqual(m['balanced_accuracy'], .5)
        self.assertAlmostEqual(m['binary_nll'], -np.log(.1)/2)

    def test_missing_duplicate_and_extra_fail(self):
        rows = [{'id':'a', 'condition':c, 'log_probs':np.log([.3,.7]).tolist()} for c in CONDITIONS]
        self.assertEqual(set(validate_predictions([{'id':'a'}], rows)), set(CONDITIONS))
        for invalid in (rows[:-1], rows+[rows[0]], rows+[dict(rows[0], id='other')]):
            with self.assertRaises(ValueError): validate_predictions([{'id':'a'}], invalid)

    def test_invalid_probabilities_fail(self):
        for lp in ([0,0], [float('nan'),0], [0], [float('-inf'),0]):
            with self.assertRaises(ValueError):
                validate_predictions([{'id':'a'}], [{'id':'a','condition':'visual_text','log_probs':lp}])

if __name__ == '__main__': unittest.main()
