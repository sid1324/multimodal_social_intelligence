import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from replay_seed43_boundary import compare_update
from test_h1_training import trainer


class BoundaryReplayTest(unittest.TestCase):
    def test_eight_updates_restore_full_schedule_optimizer_and_rng(self):
        def make():
            obj, param = trainer()
            obj.schedule['units'] *= 750
            obj.schedule['steps'] = 750
            obj.forward = lambda task, row: (param + torch.rand_like(param) * .01, [0, 1])
            return obj, param
        original, expected = make()
        for index in range(520):
            original.run_update(index)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)/'checkpoint.pt'
            original.save_checkpoint(checkpoint, input_digest='a'*64)
            reference = [original.run_update(index) for index in range(520, 528)]
            expected_optimizer = copy.deepcopy(original.optimizer.state_dict())
            replay, actual = make()
            replay.load_checkpoint(checkpoint, input_digest='a'*64)
            for row in reference:
                compare_update(replay.run_update(replay.next_update), row)
            self.assertEqual(replay.next_update, 528)
            self.assertEqual(replay.schedule['steps'], 750)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for key, state in expected_optimizer['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(replay.optimizer.state_dict()['state'][key][name], value,
                                               rtol=0, atol=0)

    def test_numeric_drift_is_rejected_without_tolerance(self):
        expected = dict(update=520, source='normlens', weighted_loss=.5,
                        gradient_norm_before_clip=2., lr=1e-4)
        actual = dict(expected, weighted_loss=.5000000000000001)
        with self.assertRaises(ValueError):
            compare_update(actual, expected)

    def test_missing_activation_stops_before_gpu_import_or_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'activation.json').write_text(json.dumps({'status': 'prepared_not_activated'}))
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('replay_seed43_boundary.py')),
                '--source-checkpoint', str(root/'absent.pt'), '--profile', str(root/'absent.json'),
                '--model-dir', str(root/'absent_model'), '--output', str(root/'output'),
                '--activation', str(root/'activation.json'), '--max-seconds', '900'],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Recorded budget and native acceptance gates required', result.stderr)
            self.assertFalse((root/'output').exists())


if __name__ == '__main__':
    unittest.main()
