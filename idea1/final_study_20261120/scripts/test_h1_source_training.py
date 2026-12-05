import unittest
import tempfile
from pathlib import Path
import torch
from h1_source_training import H1Trainer
from grounded_norm_sft.objective import vote_ce


def trainer(count=3):
    p = torch.nn.Parameter(torch.tensor([.2, -.1, .7]))
    ids = [str(i) for i in range(count)]
    schedule = {'arm': 'videonorms_only', 'learning_rate': 1e-4,
                'lr_policy': 'constant_from_first_step_no_warmup', 'gradient_clip': 1,
                'optimizer_reset_at_source_boundary': False, 'steps': 1,
                'units': [{'task': 'videonorms', 'ids': ids, 'loss_denominator': 16, 'source_weight': 1}]}
    obj = H1Trainer([('p', p)], lambda task, row: (p, [0, 1]), schedule,
                    {'videonorms': {i: {} for i in ids}},
                    {'videonorms': {i: [.75, .25] for i in ids}})
    return obj, p


class TrainingTest(unittest.TestCase):
    def test_other_source_cannot_enter_source_only_arm(self):
        t, p = trainer()
        wrong = dict(t.schedule, arm='normbank_only')
        with self.assertRaises(ValueError):
            H1Trainer([('p',p)],t.forward,wrong,t.inputs,t.targets)

    def test_resume_matches_uninterrupted_optimizer_and_rng(self):
        def two_steps():
            t, p = trainer()
            t.schedule['units'] *= 2
            t.schedule['steps'] = 2
            return t, p
        full, expected = two_steps()
        full.run_update(0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            full.save_checkpoint(path, input_digest='a' * 64)
            expected_rng = torch.rand(4)
            full.run_update(1)
            resumed, actual = two_steps()
            resumed.load_checkpoint(path, input_digest='a' * 64)
            torch.testing.assert_close(torch.rand(4), expected_rng, rtol=0, atol=0)
            resumed.run_update(1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(resumed.next_update, 2)
            for key, value in full.optimizer.state[expected].items():
                torch.testing.assert_close(resumed.optimizer.state[actual][key], value,
                                           rtol=0, atol=0)
            bad, _ = two_steps()
            with self.assertRaises(ValueError):
                bad.load_checkpoint(path, input_digest='b' * 64)
            bad.schedule['arm'] = 'mixture'
            with self.assertRaises(ValueError):
                bad.load_checkpoint(path, input_digest='a' * 64)

    def test_partial_gradient_matches_fixed_denominator(self):
        t, p = trainer()
        t.backward_unit(t.schedule['units'][0])
        ref = p.detach().clone().requires_grad_()
        (3 * vote_ce(ref, [0, 1], [.75, .25]) / 16).backward()
        torch.testing.assert_close(p.grad, ref.grad)
        # Unlisted vocabulary tokens still receive gradient: full-vocabulary CE.
        self.assertGreater(float(p.grad[2]), 0)

    def test_constant_lr_and_duplicate_update_refused(self):
        t, p = trainer()
        receipt = t.run_update(0)
        self.assertEqual(receipt['lr'], 1e-4)
        with self.assertRaises(ValueError): t.run_update(0)

    def test_nonfinite_stops_before_optimizer(self):
        t, p = trainer()
        t.forward = lambda task, row: (p * float('nan'), [0, 1])
        before = p.detach().clone()
        with self.assertRaises(ValueError): t.run_update(0)
        torch.testing.assert_close(before, p)
        self.assertEqual(t.next_update, 0)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                t.save_checkpoint(Path(folder) / 'invalid.pt', input_digest='a' * 64)


class CoreParityTest(unittest.TestCase):
    def test_same_updates_as_original_optimizer(self):
        from h1_training import H1Trainer as CoreTrainer
        reverse, actual = trainer()
        expected = torch.nn.Parameter(actual.detach().clone())
        schedule = dict(reverse.schedule, arm='curriculum')
        core = CoreTrainer([('p', expected)], lambda task, row: (expected, [0, 1]),
                           schedule, reverse.inputs, reverse.targets)
        for t in (core, reverse):
            t.schedule['units'] *= 3
            t.schedule['steps'] = 3
        for i in range(3):
            self.assertEqual(core.run_update(i), reverse.run_update(i))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for key, value in core.optimizer.state[expected].items():
            torch.testing.assert_close(reverse.optimizer.state[actual][key], value,
                                       rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
