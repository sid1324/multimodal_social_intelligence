"""Charge evaluator imports to the reservation without changing evaluator identity."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    args = sys.argv[1:]
    script = Path(args[0]).resolve()
    position = args.index('--max-seconds') + 1
    requested = int(args[position])
    started = time.monotonic()
    sys.path.insert(0, str(script.parent))
    namespace = runpy.run_path(str(script), run_name='scheduled_evaluator')
    import_seconds = time.monotonic() - started
    deadline = datetime(2026, 11, 23, 0, 34, tzinfo=timezone.utc).timestamp()
    job_end = float(os.environ.get('SLURM_JOB_END_TIME', deadline + 180))
    remaining = int(min(requested - import_seconds,
                        deadline - time.time(), job_end - 180 - time.time()))
    print(json.dumps({'event': 'evaluation_import_budget',
                      'import_seconds': import_seconds,
                      'requested_seconds': requested,
                      'remaining_seconds': remaining}), flush=True)
    if remaining < 600:
        raise SystemExit('Insufficient reservation after imports; no inference started')
    args[position] = str(remaining)
    sys.argv = args
    namespace['main']()


if __name__ == '__main__':
    main()
