"""Strict final-checkpoint gate for the separately prepared source-only controls."""
import hashlib
import json
from pathlib import Path

FINAL_STEPS = {'normbank_only': 264, 'normlens_only': 264, 'videonorms_only': 222}

def validate_source_run(run, root):
    root = Path(root)
    arm, seed = run['arm'], run['seed']
    if arm not in FINAL_STEPS or seed not in (17, 29, 43):
        raise ValueError('Unknown source-only arm or seed')
    steps = FINAL_STEPS[arm]
    if run['mode'] != 'train' or run['status'] != 'complete' or run['next_update'] != steps:
        raise ValueError('Complete prescribed source-only final checkpoint required')
    schedule_path = root / f'data/control_schedules/{arm}_seed{seed}.json'
    schedule = json.loads(schedule_path.read_text())
    if (schedule['arm'], schedule['seed'], schedule['steps']) != (arm, seed, steps):
        raise ValueError('Source-only schedule identity mismatch')
    if run['data']['schedule'] != hashlib.sha256(schedule_path.read_bytes()).hexdigest():
        raise ValueError('Source-only schedule hash mismatch')
    expected = {name: hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest()
                for name in ('run_h1_source.py', 'h1_source_inputs.py',
                             'h1_source_training.py', 'videonorms_runtime.py')}
    if run['code'] != expected:
        raise ValueError('Source-only training code differs from the reviewed runner')
    return steps
