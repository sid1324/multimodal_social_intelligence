import unittest
from datetime import datetime, timezone
import subprocess
from slurm_reservation import current_job_end


class ReservationRefresh(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 11, 22, 4, 50, 18, tzinfo=timezone.utc).timestamp()
        self.env = {'SLURM_JOB_ID': '24350699', 'SLURM_JOB_END_TIME': str(self.start+1800)}

    def query(self, end='05:37:18', job='24350699', state='RUNNING'):
        return lambda _: f'JobId={job} JobState={state} StartTime=2026-11-22T04:50:18 EndTime=2026-11-22T{end}'

    def test_observed_30_to_47_minute_discrepancy_and_child_environment(self):
        end, receipt = current_job_end(0, environment=self.env, now=self.start+60, query=self.query())
        self.assertEqual(end, self.start+47*60)
        self.assertEqual(float(self.env['SLURM_JOB_END_TIME']), end)
        self.assertEqual(receipt['source'], 'scontrol_UTC')

    def test_shortened_reservation_is_honored(self):
        end, _ = current_job_end(0, environment=self.env, now=self.start+60, query=self.query('05:10:18'))
        self.assertEqual(end, self.start+20*60)

    def test_wrong_job_state_malformed_and_query_failure_fall_back(self):
        def fail(_): raise subprocess.TimeoutExpired('scontrol', 10)
        for query in (self.query(job='999'), self.query(state='PENDING'),
                      self.query(end='Unknown'), lambda _: '', fail):
            env = dict(self.env)
            end, receipt = current_job_end(0, environment=env, now=self.start+60, query=query)
            self.assertEqual(end, self.start+1800)
            self.assertEqual(receipt['source'], 'environment')
            self.assertEqual(env, self.env)

    def test_no_job_id_does_not_query(self):
        end, _ = current_job_end(1234, environment={}, query=lambda _: self.fail('unexpected query'))
        self.assertEqual(end, 1234)


if __name__ == '__main__': unittest.main()
