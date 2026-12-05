"""Preserve an existing recovery file; never alter training or claim exact stage state."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import time

root = Path('/content/norms-study/final_study_20261120/runs/colab_h1_curriculum_seed43')
out = root / 'diagnostic_pre528'
out.mkdir(exist_ok=False)  # duplicate invocation must not overwrite evidence
stop = time.monotonic() + 7200

def receipt(status, **details):
    data = {'status': status, 'pid': os.getpid(), 'utc': datetime.now(timezone.utc).isoformat(),
            'scope': 'Recovery copy only; internal index and exact replay unvalidated', **details}
    (out / 'preservation.json').write_text(json.dumps(data, indent=2)+'\n')

receipt('waiting_for_metadata_520_to_527')
while time.monotonic() < stop:
    run = json.loads((root / 'run.json').read_text())
    n = run.get('next_update', 0)
    if n >= 528 or run['status'] != 'running':
        receipt('window_missed_or_training_stopped', metadata_next_update=n)
        break
    if n >= 520:
        # The trainer atomically replaces checkpoint.pt. Opening it binds one complete inode.
        with (root / 'checkpoint.pt').open('rb') as source, (out / 'checkpoint.pt').open('xb') as dest:
            shutil.copyfileobj(source, dest)
        raw = (out / 'checkpoint.pt').read_bytes()
        (out / 'observed_run.json').write_text(json.dumps(run, indent=2)+'\n')
        receipt('copied_internal_index_unverified', metadata_next_update=n,
                checkpoint_sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))
        break
    time.sleep(2)
else:
    receipt('timeout_no_copy')
