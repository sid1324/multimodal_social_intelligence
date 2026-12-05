"""Operational queue for the frozen complete A100 secondary tier."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path('/content/norms-study/final_study_20261120')
OUT = ROOT/'runs/colab_secondary_v2'
PYTHON = '/content/norms-runtime/bin/python'
PROFILE = ROOT/'audit/h1-profile-colab-a100-v1.json'
MODELS = [('base', None)] + [(a, s) for s in (17, 29, 43)
                            for a in ('curriculum', 'mixture')]
PINS = {'evaluate_retention.py': 'e41442b76b7978f1023b5ba9fe330c39c82647c7a1072e8c94acfa96205fa642',
        'evaluate_videonorms.py': 'ef99f046d1401ccb443176bb04f958ffbaaded40695a2a9d6e4bf99737901a56'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Exclusive claim prevents duplicate queues; failures remain visible.
    with (OUT/'queue_claim.json').open('x') as f:
        json.dump({'started_unix': time.time(), 'models': MODELS}, f)
    assert hashlib.sha256(PROFILE.read_bytes()).hexdigest() == 'f257f6d4b9b04ef502f03723389f1e1d6c858e0c864ba32ad3a84561ac4df3f4'
    for name, digest in PINS.items():
        assert hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() == digest
    assert json.loads(Path('/content/norms-all6-checkpoints-verified.json').read_text())['status'] == 'all6_original_final_checkpoint_sha256_match'
    start = time.monotonic()
    # Retention first keeps the active NCSA VideoNorms cell unduplicated.
    for task, cap, count in [('retention', 1200, 2291), ('videonorms', 900, 392)]:
        for arm, seed in MODELS:
            if time.monotonic()-start > 17640:
                raise RuntimeError('Whole-tier reservation exhausted')
            if task == 'videonorms' and arm == 'mixture' and seed == 29:
                assert (OUT/'ncsa_task8_terminal_verified.json').exists(), 'Wait for NCSA task8 terminal verification'
            name = f'delta_{task}_{arm}_{seed}_v1'
            if task == 'videonorms' and arm == 'base':
                name = 'delta_videonorms_base_v1'
            output = OUT/name
            command = [PYTHON, str(ROOT/'scripts'/f'evaluate_{task}.py'),
                       '--model-dir', '/content/models/qwen35-9b',
                       '--profile', str(PROFILE), '--output', str(output),
                       '--max-seconds', str(cap)]
            if seed is not None:
                command += ['--adapter-run', str(ROOT/'runs'/f'colab_h1_{arm}_seed{seed}')]
            print(json.dumps({'event': 'cell_start', 'task': task, 'arm': arm, 'seed': seed}), flush=True)
            with (OUT/f'{name}.log').open('x') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            receipt = json.loads((output/'run.json').read_text())
            assert receipt['status'] == 'complete' and receipt['completed'] == count
            print(json.dumps({'event': 'cell_complete', 'task': task, 'arm': arm, 'seed': seed}), flush=True)
    (OUT/'queue_complete.json').write_text(json.dumps({'completed_cells': 14}))


if __name__ == '__main__':
    main()
