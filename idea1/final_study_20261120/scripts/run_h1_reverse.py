"""Isolated H1 runner with bounded execution and update-boundary checkpoints.

`accept` runs disposable full optimizer updates from each source. `train` also
requires an acceptance receipt from the same device/runtime and an explicit
wall-time bound. It never selects checkpoints using evaluation outcomes.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from grounded_norm_sft.runtime.model import load_model, NativeForward, set_train_mode, set_determinism
from grounded_norm_sft.runtime.lora import apply_lora
from h1_reverse_training import H1Trainer
from h1_reverse_inputs import H1Inputs, sha


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['accept', 'train'], required=True)
    ap.add_argument('--arm', choices=['reverse'], required=True)
    ap.add_argument('--seed', type=int, choices=[17, 29, 43], required=True)
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--acceptance', type=Path)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-seconds', type=int, required=True)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    from datetime import datetime, timezone
    if args.mode == "train" and datetime.now(timezone.utc) >= datetime(2026,11,22,9,34,tzinfo=timezone.utc):
        raise ValueError("New training cutoff reached")
    if args.max_seconds < 600 or args.max_seconds > 12 * 3600:
        raise ValueError('Explicit 10 minute to 12 hour execution bound required')
    profile = json.loads(args.profile.read_text())
    if profile['status'] != 'passed_forward_backward_only':
        raise ValueError('Longest-input GPU profile has not passed')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).strip()
    actual = {'name': props.name, 'vram': props.total_memory, 'driver': driver,
              'torch': torch.__version__, 'cuda': torch.version.cuda}
    if actual != profile['hardware']:
        raise ValueError('Profile hardware differs from current device')
    environment = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    if environment != profile['environment']:
        raise ValueError('Installed environment differs from accepted profile')
    code = {p.name: sha(p) for p in (Path(__file__), ROOT/'scripts/h1_reverse_inputs.py',
                                    ROOT/'scripts/h1_reverse_training.py', ROOT/'scripts/videonorms_runtime.py')}
    if args.mode == 'train':
        if args.acceptance is None:
            raise ValueError('Full-update and checkpoint acceptance required')
        accepted = json.loads(args.acceptance.read_text())
        if (accepted['status'] != 'accepted' or accepted['hardware'] != actual or
                accepted['code'] != code or accepted['profile_sha256'] != sha(args.profile)):
            raise ValueError('Acceptance receipt is missing or stale')
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output/'run.json'
    checkpoint = args.output/'checkpoint.pt'
    if receipt_path.exists() and not args.resume:
        raise ValueError('Run exists; explicit resume required')
    if args.resume and args.mode != 'train':
        raise ValueError('Acceptance is disposable, never resumed')
    start = time.monotonic()
    set_determinism()
    pins = profile['prospective_pins']
    data = H1Inputs(pins, ROOT/f'data/control_schedules/{args.arm}_seed{args.seed}.json')
    contract = {'data': data.contract, 'code': code, 'hardware': actual,
                'profile_sha256': sha(args.profile), 'seed': args.seed, 'arm': args.arm}
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    report = dict(contract, status='initializing', mode=args.mode, next_update=0)
    write(receipt_path, report)
    model, model_receipt = load_model(args.model_dir, pins)
    model, report['lora'] = apply_lora(model, args.seed)
    report['model'] = model_receipt
    set_train_mode(model)
    native = NativeForward(model, 'cuda')
    def forward(task, row):
        ser = data.serialize(task, row)
        return native(ser, grad=True), ser.answer_token_ids
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    schedule = data.schedule
    if args.mode == 'accept':
        schedule = dict(schedule)
        schedule['units'] = [next(u for u in data.schedule['units'] if u['task'] == task)
                             for task in ('normbank', 'normlens', 'videonorms')]
        schedule['steps'] = 3
    trainer = H1Trainer(params, forward, schedule, data.inputs, data.targets)
    if args.resume:
        trainer.load_checkpoint(checkpoint, input_digest=digest)
    report['status'] = 'running'
    write(receipt_path, report)
    longest_update = 60.0
    try:
        with (args.output/'updates.jsonl').open('a') as log:
            while trainer.next_update < schedule['steps']:
                if time.monotonic() - start + max(120, longest_update * 2) >= args.max_seconds:
                    report['status'] = 'incomplete_time_bound'
                    break
                torch.cuda.synchronize()
                t = time.monotonic()
                result = trainer.run_update(trainer.next_update)
                torch.cuda.synchronize()
                result['seconds'] = time.monotonic() - t
                longest_update = max(longest_update, result['seconds'])
                result['peak_memory'] = torch.cuda.max_memory_allocated()
                log.write(json.dumps(result)+'\n')
                log.flush()
                report['next_update'] = trainer.next_update
                if trainer.next_update % 10 == 0 or args.mode == 'accept':
                    trainer.save_checkpoint(checkpoint, input_digest=digest)
                write(receipt_path, report)
            else:
                report['status'] = 'complete' if args.mode == 'train' else 'accepted'
        trainer.save_checkpoint(checkpoint, input_digest=digest)
        if args.mode == 'accept' and report['status'] == 'accepted':
            # Verify exact adapter and optimizer reload on this actual device.
            before = {n: p.detach().clone() for n, p in params}
            optimizer_before = trainer.optimizer.state_dict()
            reloaded = H1Trainer(params, forward, schedule, data.inputs, data.targets)
            reloaded.load_checkpoint(checkpoint, input_digest=digest)
            assert reloaded.next_update == 3
            for n, p in params:
                assert torch.equal(before[n], p)
            for key, state in optimizer_before['state'].items():
                for name, value in state.items():
                    restored = reloaded.optimizer.state_dict()['state'][key][name]
                    assert torch.equal(value, restored) if torch.is_tensor(value) else value == restored
            report['gpu_checkpoint_reload'] = 'exact_parameters_and_optimizer'
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-start
        write(receipt_path, report)


if __name__ == '__main__':
    main()
