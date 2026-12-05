"""Read this running allocation's current end; never alter the allocation."""
from datetime import datetime, timezone
import math
import os
import re
import subprocess
import time


def current_job_end(fallback, *, environment=None, now=None, query=None):
    env = os.environ if environment is None else environment
    now = time.time() if now is None else now
    previous = float(env.get('SLURM_JOB_END_TIME', fallback))
    if not math.isfinite(previous):
        raise ValueError('Nonfinite scheduler end')
    job = env.get('SLURM_JOB_ID', '')
    receipt = dict(event='scheduler_end_refresh', job_id=job,
                   environment_end=previous, selected_end=previous, source='environment')
    if not re.fullmatch(r'[0-9]+', job):
        receipt['reason'] = 'No numeric allocation ID; no scheduler query'
        return previous, receipt
    try:
        if query is None:
            raw = subprocess.check_output(
                ['scontrol', 'show', 'job', job, '-o'], text=True, timeout=10,
                env={**env, 'TZ': 'UTC'}, stderr=subprocess.PIPE)
        else:
            raw = query(job)
        fields = dict(token.split('=', 1) for token in raw.split() if '=' in token)
        if fields.get('JobId') != job or fields.get('JobState') != 'RUNNING':
            raise ValueError('Scheduler result is not this running allocation')
        parse = lambda key: datetime.strptime(fields[key], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
        start, end = parse('StartTime'), parse('EndTime')
        if not start <= now + 5 or not 0 < end - start <= 48 * 3600:
            raise ValueError('Invalid allocation times')
        receipt.update(selected_end=end, source='scontrol_UTC', start_time=start)
        # Child wrapper must use the same verified end, including a shorter one.
        env['SLURM_JOB_END_TIME'] = str(end)
        return end, receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        receipt['reason'] = type(exc).__name__
        return previous, receipt
