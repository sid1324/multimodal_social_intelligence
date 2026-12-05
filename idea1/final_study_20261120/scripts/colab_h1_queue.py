"""Fixed six-cell training queue; no evaluation-driven choices or extra purchases."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT/'audit/h1-profile-colab-a100-v1.json'
ACCEPT = ROOT/'runs/colab_accept_v1/run.json'
ORDER = [(17, 'curriculum'), (17, 'mixture'), (29, 'mixture'),
         (29, 'curriculum'), (43, 'curriculum'), (43, 'mixture')]
TRAIN_CUTOFF = datetime(2026,11,22,9,34,tzinfo=timezone.utc).timestamp()


def main():
    start = time.monotonic()
    state = {'status': 'running', 'order': ORDER, 'cells': [],
             'max_queue_seconds': 20*3600, 'max_cell_seconds': 12600,
             'scope': 'fixed training only; evaluation and publication decision still required'}
    state_path = ROOT/'runs/colab_queue.json'
    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path)
    save()
    for seed, arm in ORDER:
        if time.time() >= TRAIN_CUTOFF or time.monotonic()-start+12600 > 20*3600:
            state['status'] = 'stopped_at_prospective_time_bound'
            save()
            return
        out = ROOT/f'runs/colab_h1_{arm}_seed{seed}'
        out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT/'scripts/run_h1.py'), '--mode', 'train',
            '--arm', arm, '--seed', str(seed), '--profile', str(PROFILE),
            '--acceptance', str(ACCEPT), '--model-dir', '/content/models/qwen35-9b',
            '--output', str(out), '--max-seconds', '12600']
        if (out/'run.json').exists():
            previous = json.loads((out/'run.json').read_text())
            if previous['status'] == 'complete':
                state['cells'].append({'seed': seed, 'arm': arm, 'status': 'previously_complete'})
                save()
                continue
            command.append('--resume')
        state['current'] = {'seed': seed, 'arm': arm}
        save()
        with (out/'process.log').open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        receipt = json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else {}
        state['cells'].append({'seed': seed, 'arm': arm, 'returncode': result.returncode,
                               'status': receipt.get('status', 'no_receipt')})
        if result.returncode or receipt.get('status') != 'complete':
            state['status'] = 'stopped_on_incomplete_cell'
            save()
            return
        save()
    state['status'] = 'six_training_cells_complete_not_evaluated'
    save()


if __name__ == '__main__':
    main()
