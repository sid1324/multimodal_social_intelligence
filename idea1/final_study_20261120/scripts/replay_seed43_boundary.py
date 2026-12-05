"""Isolated, explicitly gated 520-to-528 diagnostic; never a core training run."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = '05a98270843d4504d4d22f020faacddeeb58923ae441d0038db9288e40996436'
CUTOFF = datetime(2026, 11, 22, 9, 34, tzinfo=timezone.utc).timestamp()
FIELDS = ('update', 'source', 'weighted_loss', 'gradient_norm_before_clip', 'lr')


def compare_update(actual, expected):
    mismatches = {k: [expected[k], actual[k]] for k in FIELDS if actual[k] != expected[k]}
    if mismatches:
        raise ValueError(f'Replay differs from original scalar log: {mismatches}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-checkpoint', type=Path, required=True)
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--activation', type=Path, required=True)
    ap.add_argument('--max-seconds', type=int, required=True)
    ap.add_argument('--acceptance-only', action='store_true', help='One-update native checkpoint check; never stage528 evidence')
    args = ap.parse_args()
    start = time.monotonic()
    activation = json.loads(args.activation.read_text())
    if args.acceptance_only:
        if (activation.get('status') != 'technical_checkpoint_acceptance' or
                activation.get('source_checkpoint_sha256') != SOURCE_SHA or
                args.max_seconds > 900):
            raise ValueError('Explicit bounded technical checkpoint acceptance required')
    elif (activation.get('status') != 'activated_after_core_and_evaluation_reserve' or
            activation.get('source_checkpoint_sha256') != SOURCE_SHA or
            not activation.get('budget_receipt') or not activation.get('native_acceptance_receipt')):
        raise ValueError('Recorded budget and native acceptance gates required')
    if not 600 <= args.max_seconds <= 1800 or time.time() + args.max_seconds >= CUTOFF:
        raise ValueError('Replay must fit a bounded reservation before training cutoff')
    if args.output.exists() or args.source_checkpoint.resolve().is_relative_to(args.output.resolve()):
        raise ValueError('Fresh isolated output required; source must remain read-only')
    for seed in (17, 29, 43):
        for arm in ('curriculum', 'mixture'):
            run = json.loads((ROOT/f'runs/colab_h1_{arm}_seed{seed}/run.json').read_text())
            if run['status'] != 'complete' or run['next_update'] != 750:
                raise ValueError('All six original core cells must finish first')
    from run_h1 import (torch, sha, write, H1Inputs, H1Trainer, set_determinism,
                        load_model, apply_lora, set_train_mode, NativeForward)
    if sha(args.source_checkpoint) != SOURCE_SHA:
        raise ValueError('Recovery checkpoint changed')
    reference = json.loads((ROOT/'audit/seed43_stage528_replay_reference.json').read_text())
    if reference['source_checkpoint_sha256'] != SOURCE_SHA:
        raise ValueError('Wrong replay reference')
    original_dir = ROOT/'runs/colab_h1_curriculum_seed43'
    if sha(original_dir/'updates.jsonl') != reference['original_log_sha256']:
        raise ValueError('Original training log changed')
    original_rows = [json.loads(line) for line in (original_dir/'updates.jsonl').read_text().splitlines()]
    expected_rows = original_rows[520:528]
    if expected_rows != reference['replay_expected_updates']:
        raise ValueError('Replay reference differs from original log')
    if args.acceptance_only:
        expected_rows = expected_rows[:1]
    target_update = 521 if args.acceptance_only else 528
    original = json.loads((original_dir/'run.json').read_text())
    profile = json.loads(args.profile.read_text())
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    actual = dict(name=props.name, vram=props.total_memory,
                  driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                                  '--format=csv,noheader'], text=True).strip(),
                  torch=torch.__version__, cuda=torch.version.cuda)
    environment = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    if actual != original['hardware'] or actual != profile['hardware'] or environment != profile['environment']:
        raise ValueError('Original accepted runtime required')
    if sha(args.profile) != original['profile_sha256']:
        raise ValueError('Original profile required')
    if any(sha(ROOT/'scripts'/name) != digest for name, digest in original['code'].items()):
        raise ValueError('Core source code changed')
    set_determinism()
    data = H1Inputs(profile['prospective_pins'], ROOT/'data/schedules/curriculum_seed43.json')
    contract = {k: original[k] for k in ('data', 'code', 'hardware', 'profile_sha256', 'seed', 'arm')}
    if data.contract != contract['data']:
        raise ValueError('Original inputs changed')
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True)
    report = dict(status='initializing', scope=('technical_one_update_acceptance' if args.acceptance_only else 'seed43_only_reconstructed_stage_diagnostic'),
                  source_checkpoint_sha256=SOURCE_SHA, next_update=520,
                  scalar_match_is_not_original_tensor_identity=True,
                  replay_script_sha256=sha(__file__))
    write(args.output/'replay.json', report)
    try:
        model, model_receipt = load_model(args.model_dir, profile['prospective_pins'])
        model, lora = apply_lora(model, 43)
        if model_receipt != original['model'] or lora != original['lora']:
            raise ValueError('Original model and initialization receipts required')
        set_train_mode(model)
        native = NativeForward(model, 'cuda')
        def forward(task, row):
            ser = data.serialize(task, row)
            return native(ser, grad=True), ser.answer_token_ids
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        trainer = H1Trainer(params, forward, data.schedule, data.inputs, data.targets)
        trainer.load_checkpoint(args.source_checkpoint, input_digest=digest)
        if trainer.next_update != 520:
            raise ValueError('Expected exact internal step520')
        with (args.output/'updates.jsonl').open('x') as log:
            for expected in expected_rows:
                if time.monotonic() - start + 120 >= args.max_seconds or time.time() + 120 >= CUTOFF:
                    raise TimeoutError('Replay reservation exhausted; diagnostic incomplete')
                result = trainer.run_update(trainer.next_update)
                torch.cuda.synchronize()
                log.write(json.dumps(result)+'\n'); log.flush()
                report['next_update'] = trainer.next_update
                compare_update(result, expected)
        if trainer.next_update != target_update:
            raise ValueError('Exact diagnostic boundary not reached')
        trainer.save_checkpoint(args.output/'checkpoint.pt', input_digest=digest)
        report.update(status=('native_checkpoint_acceptance_passed' if args.acceptance_only else 'reconstructed_scalar_agreement'), checkpoint_sha256=sha(args.output/'checkpoint.pt'))
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-start
        write(args.output/'replay.json', report)


if __name__ == '__main__':
    main()
