"""Explicitly gated complete-tier H200 secondary evaluation; no training."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from slurm_reservation import current_job_end
import time

ROOT = Path(__file__).resolve().parents[1]
CELLS = [('base', None)] + [(a, s) for s in (17, 29, 43) for a in ('curriculum', 'mixture')]
STOP = datetime(2026, 11, 23, 0, 34, tzinfo=timezone.utc).timestamp()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_spec(index):
    if not 0 <= index < 14:
        raise ValueError('Fixed fourteen-task tier required')
    arm, seed = CELLS[index // 2]
    task = ('videonorms', 'retention')[index % 2]
    name = ('delta_videonorms_base_v1' if task == 'videonorms' and arm == 'base'
            else f'delta_{task}_{arm}_{seed}_v1')
    return task, arm, seed, name


def build_command(index, root, now, job_end):
    task, arm, seed, name = task_spec(index)
    policy = json.loads((root/'audit/h200_secondary_policy.json').read_text())
    if policy.get('status') != 'activated' or policy.get('policy') != 'h1_secondary_all7_h200_v1':
        raise ValueError('Complete H200 secondary tier not activated')
    if policy.get('task_indices') != list(range(14)):
        raise ValueError('Incomplete tier policy')
    for relative, expected in policy['required_files'].items():
        if sha(root/relative) != expected:
            raise ValueError('Policy-bound file changed: '+relative)
    remaining = int(min(STOP-now, job_end-180-now, 3300))
    if remaining < 600:
        raise ValueError('Insufficient reservation; preserve outputs')
    profile = root/'audit/h1-profile-24347871.json'
    command = [sys.executable, str(root/'scripts/eval_scheduler_entry.py'),
               str(root/f'scripts/evaluate_{task}.py'), '--model-dir',
               str(root.parent/'models/qwen35-9b'), '--profile', str(profile),
               '--output', str(root/'runs/h200_secondary_v1'/name),
               '--max-seconds', str(remaining)]
    if seed is not None:
        if not (root.parent/'colab_checkpoints/20261121T213444Z/COMPLETE').exists():
            raise ValueError('Verified checkpoint snapshot marker missing')
        adapter = root.parent/'colab_checkpoints/20261121T213444Z/final_study_20261120/runs'/f'colab_h1_{arm}_seed{seed}'
        receipt = json.loads((adapter/'run.json').read_text())
        if (receipt.get('status'), receipt.get('next_update'), receipt.get('arm'), receipt.get('seed')) != ('complete', 750, arm, seed):
            raise ValueError('Wrong final adapter receipt')
        if sha(adapter/'checkpoint.pt') != policy['checkpoints'][f'{arm}_{seed}']:
            raise ValueError('Final checkpoint changed')
        command += ['--adapter-run', str(adapter)]
    return command


def main():
    index = int(sys.argv[1])
    job_end, timing = current_job_end(STOP)
    print(json.dumps(timing), flush=True)
    command = build_command(index, ROOT, time.time(), job_end)
    print(json.dumps({'task_index': index, 'command': command}), flush=True)
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
