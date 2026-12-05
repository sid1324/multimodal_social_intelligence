"""Run the original fixed32 diagnostics only after the paired primary is complete."""
import json
from pathlib import Path
import subprocess
import sys
import time

from collect_h1_results import verified_json, sha
from delta_eval_dispatch import CELLS, EVAL_STOP
from slurm_reservation import current_job_end

ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = ROOT.parent


def command_for(index):
    arm, seed = CELLS[index]
    primary = ROOT/f'runs/delta_ego_{arm}_{seed}_v1'
    manifest = verified_json(primary/'manifest.json')
    identity = verified_json(primary/'identity.json')
    if (manifest['complete'] is not True or manifest['predicted'] != 400 or
            manifest['failed'] or manifest['decode_failed'] or
            manifest['identity'] != identity or identity['arm'] != arm or
            identity.get('seed') != seed):
        raise ValueError('Paired complete primary evaluation required')
    if sha(primary/'predictions.jsonl') != manifest['predictions_sha256']:
        raise ValueError('Primary predictions changed')
    job_end, timing = current_job_end(EVAL_STOP)
    print(json.dumps(timing), flush=True)
    remaining = min(10500, int(min(EVAL_STOP, job_end-180)-time.time()))
    if remaining < 600:
        raise ValueError('Evaluation cutoff reached')
    command = [sys.executable, str(ROOT/'scripts/eval_scheduler_entry.py'),
        str(ROOT/'scripts/evaluate_h1_ego_diag.py'),
        '--model-dir', str(TASK_ROOT/'models/qwen35-9b'),
        '--profile', str(ROOT/'audit/h1-profile-24295629.json'),
        '--primary-run', str(primary),
        '--output', str(ROOT/f'runs/delta_ego_diag_{arm}_{seed}_v1'),
        '--max-seconds', str(remaining)]
    if seed is not None:
        for snapshot in sorted((TASK_ROOT/'colab_checkpoints').iterdir(), reverse=True):
            adapter = snapshot/f'final_study_20261120/runs/colab_h1_{arm}_seed{seed}'
            if not (snapshot/'COMPLETE').exists() or not (adapter/'run.json').exists():
                continue
            if sha(adapter/'run.json') != identity['training_receipt_sha256']:
                continue
            if not (adapter/'checkpoint.pt').exists() or sha(adapter/'checkpoint.pt') != identity['checkpoint_sha256']:
                continue
            command += ['--adapter-run', str(adapter)]
            break
        else:
            raise ValueError('Exact primary adapter unavailable; no diagnostic substitution')
    return command


if __name__ == '__main__':
    command = command_for(int(sys.argv[1]))
    print(json.dumps({'command': command}), flush=True)
    subprocess.run(command, check=True)
