"""Reservation accounting tests; no model loading or scientific outcomes."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import eval_scheduler_entry as entry


class ReservationTests(unittest.TestCase):
    def invoke(self, requested, import_seconds, job_seconds=None):
        now = datetime(2026, 11, 21, 12, tzinfo=timezone.utc).timestamp()
        observed = {}

        def load(path, run_name):
            observed['loaded'] = path
            return {'main': lambda: observed.update(argv=list(sys.argv))}

        environment = {} if job_seconds is None else {
            'SLURM_JOB_END_TIME': str(now + job_seconds)}
        with patch.object(sys, 'argv', ['entry', 'fake.py', '--max-seconds',
                                      str(requested), '--unchanged', 'value']), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.dict(os.environ, environment, clear=True), \
                patch.object(entry.runpy, 'run_path', side_effect=load), \
                patch.object(entry.time, 'monotonic', side_effect=[100, 100 + import_seconds]), \
                patch.object(entry.time, 'time', return_value=now):
            try:
                entry.main()
            except SystemExit as exc:
                observed['exit'] = str(exc)
        return observed

    def test_import_time_is_charged_and_arguments_preserved(self):
        result = self.invoke(900, 12)
        self.assertEqual(result['loaded'], str(Path('fake.py').resolve()))
        self.assertEqual(result['argv'], ['fake.py', '--max-seconds', '888',
                                          '--unchanged', 'value'])

    def test_scheduler_end_reserves_three_minutes(self):
        result = self.invoke(2000, 12, job_seconds=900)
        self.assertEqual(result['argv'][2], '720')

    def test_insufficient_time_never_calls_evaluator_main(self):
        result = self.invoke(610, 12)
        self.assertNotIn('argv', result)
        self.assertIn('no inference started', result['exit'])


if __name__ == '__main__':
    unittest.main()
