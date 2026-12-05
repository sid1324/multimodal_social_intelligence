"""Read-only CPU audit of a COMPLETE H1 backup; GPU reload remains mandatory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import zipfile
from pathlib import Path

import torch


def verify(snapshot, schedule_path, arm, seed):
    if not (snapshot / 'COMPLETE').is_file():
        raise ValueError('Backup has no COMPLETE marker')
    run = snapshot / f'final_study_20261120/runs/colab_h1_{arm}_seed{seed}'
    receipt = json.loads((run / 'run.json').read_text())
    schedule = json.loads(schedule_path.read_text())
    for key, value in dict(arm=arm, seed=seed, mode='train', status='complete', next_update=750).items():
        if receipt.get(key) != value:
            raise ValueError(f'Final receipt mismatch: {key}')
    if schedule['arm'] != arm or schedule['seed'] != seed or schedule['steps'] != 750:
        raise ValueError('Wrong frozen schedule')
    if hashlib.sha256(schedule_path.read_bytes()).hexdigest() != receipt['data']['schedule']:
        raise ValueError('Schedule file differs from training receipt')
    checkpoint = run / 'checkpoint.pt'
    with zipfile.ZipFile(checkpoint) as archive:
        if archive.testzip() is not None:
            raise ValueError('Checkpoint archive CRC failure')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    contract = {k: receipt[k] for k in ('data', 'code', 'hardware', 'profile_sha256', 'seed', 'arm')}
    digest = lambda obj: hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    if (state['version'] != 1 or state['next_update'] != 750 or
            state['input_digest'] != digest(contract) or state['schedule_digest'] != digest(schedule)):
        raise ValueError('Checkpoint internal contract mismatch')
    params = state['parameters']
    if len(params) != 304 or sum(t.numel() for t in params.values()) != 18112512:
        raise ValueError('Unexpected adapter tensor count or size')
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in params.values()):
        raise ValueError('Non-FP32 or nonfinite adapter')
    optimizer = state['optimizer']
    ids = [i for group in optimizer['param_groups'] for i in group['params']]
    if len(ids) != 304 or len(set(ids)) != 304 or set(ids) != set(optimizer['state']):
        raise ValueError('Incomplete optimizer state')
    for group in optimizer['param_groups']:
        if group['lr'] != 1e-4:
            raise ValueError('Learning-rate contract mismatch')
    for item in optimizer['state'].values():
        if float(item['step']) != 750:
            raise ValueError('Incomplete optimizer updates')
        for key in ('exp_avg', 'exp_avg_sq'):
            if not torch.isfinite(item[key]).all():
                raise ValueError('Nonfinite optimizer moments')
    h = hashlib.sha256()
    with checkpoint.open('rb') as source:
        for chunk in iter(lambda: source.read(8388608), b''):
            h.update(chunk)
    return dict(verified_utc=datetime.now(timezone.utc).isoformat(),
                status='passed_final_checkpoint_contract_and_optimizer', arm=arm, seed=seed,
                next_update=750, parameter_tensors=304, trainable_parameters=18112512,
                optimizer_steps=[750.0], checkpoint_sha256=h.hexdigest(), snapshot=snapshot.name,
                zip_crc_passed=True,
                scope='CPU checkpoint integrity; GPU loaded-adapter equality remains required')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--arm', choices=['curriculum', 'mixture'], required=True)
    parser.add_argument('--seed', type=int, choices=[17, 29, 43], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(verify(args.snapshot, args.schedule, args.arm, args.seed), indent=2))
