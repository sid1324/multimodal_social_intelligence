"""Dispatch a fixed full400 evaluation only when all required artifacts exist."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from slurm_reservation import current_job_end

ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = ROOT.parent
CELLS = [('base', None), ('curriculum', 17), ('mixture', 17),
         ('curriculum', 29), ('mixture', 29), ('curriculum', 43), ('mixture', 43)]
EVAL_STOP = datetime(2026,11,23,0,34,tzinfo=timezone.utc).timestamp()


def main():
    arm, seed = CELLS[int(sys.argv[1])]
    profile = ROOT/'audit/h1-profile-24295629.json'
    if not profile.exists() or json.loads(profile.read_text())['status'] != 'passed_forward_backward_only':
        raise SystemExit('NCSA model profile not ready; no evaluation attempted')
    job_end, timing = current_job_end(EVAL_STOP)
    print(json.dumps(timing), flush=True)
    now = datetime.now(timezone.utc).timestamp()
    remaining = int(min(EVAL_STOP, job_end-180) - now)
    if remaining < 600:
        raise SystemExit('Evaluation stop time reached; preserve report time')
    command = [sys.executable, str(ROOT/'scripts/evaluate_h1_ego.py'),
               '--model-dir', str(TASK_ROOT/'models/qwen35-9b'), '--profile', str(profile),
               '--cohort', 'full400', '--output', str(ROOT/f'runs/delta_ego_{arm}_{seed}_v1'),
               '--max-seconds', str(min(20500, remaining))]
    if seed is not None:
        chosen = None
        for snapshot in sorted((TASK_ROOT/'colab_checkpoints').iterdir(), reverse=True):
            run = snapshot/f'final_study_20261120/runs/colab_h1_{arm}_seed{seed}'
            receipt = run/'run.json'
            if not (snapshot/'COMPLETE').exists() or not receipt.exists() or not (run/'checkpoint.pt').exists():
                continue
            r = json.loads(receipt.read_text())
            if r.get('status') == 'complete' and r.get('next_update') == 750:
                chosen = run
                break
        if chosen is None:
            raise SystemExit(f'No complete backed-up checkpoint for {arm} seed{seed}; no inference')
        command += ['--adapter-run', str(chosen)]
    print(json.dumps({'cell': [arm, seed], 'command': command}), flush=True)
    subprocess.run([command[0], str(ROOT/'scripts/eval_scheduler_entry.py'),
                    *command[1:]], check=True)


if __name__ == '__main__':
    main()
