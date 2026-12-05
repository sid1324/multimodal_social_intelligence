"""Bounded, resumable four-role comparison; no alterations to accepted runners.

Roles share a pinned A100 tier, initialization, data and schedule. One node supplies four isolated GPU tasks. Only fully hash-verified
checkpoint progress reduces the prospective remaining-work budget.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime, timezone

S = Path(__file__).resolve().parents[1]
O = S / 'paired_parallel_v2'
ACTIVE = {'PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED'}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, p)


def sealed(p):
    p = Path(p)
    if sha(p) != Path(str(p) + '.sha256').read_text().split()[0]:
        raise ValueError('Invalid sealed file: ' + str(p))
    return json.loads(p.read_text())


def progress(role):
    root = O / 'runs' / role['name'] / role['arm']
    if not root.exists():
        return {'updates': 0, 'dev_done': 0, 'exists': False, 'selected': False}
    identity = sealed(root / 'identity.json')
    schedule = sealed(root / 'schedule.json')
    if schedule['run_seed'] != 17 or schedule['epochs'] != 3 or schedule['total_updates'] != 261:
        raise ValueError('Changed training horizon')
    if identity['arm'] != role['arm']:
        raise ValueError('Wrong checkpoint role')
    m = role['measurement']
    if identity['adapter_init'] != m['adapter_init_sha256']:
        raise ValueError('Checkpoint initialization differs')
    for field in ('port_source_sha256', 'port_pins_sha256', 'input_acceptance_sha256', 'input_contract_sha256'):
        if identity['protocol'][field] != m[field]:
            raise ValueError('Checkpoint tier/input identity differs')
    if identity['protocol'].get('paired_grounding') != m.get('paired_grounding'):
        raise ValueError('Checkpoint auxiliary identity differs')
    candidates = sorted((root / 'checkpoints').glob('u*'))
    updates = 0
    checkpoint = None
    if candidates:
        checkpoint = candidates[-1]
        manifest = sealed(checkpoint / 'MANIFEST.json')
        required = {'adapter.safetensors', 'optimizer.safetensors', 'rng.safetensors', 'state.json'}
        if set(manifest['files']) != required:
            raise ValueError('Incomplete checkpoint manifest')
        allowed = required | {'MANIFEST.json'}
        allowed |= {n + '.sha256' for n in list(allowed)}
        if {p.name for p in checkpoint.iterdir()} - allowed:
            raise ValueError('Unexpected checkpoint files')
        for name, expected in manifest['files'].items():
            if sha(checkpoint / name) != expected:
                raise ValueError('Partial or changed checkpoint')
        state = sealed(checkpoint / 'state.json')
        if state['identity'] != identity or state['total_updates'] != 261:
            raise ValueError('Resume identity mismatch')
        updates = state['next_update']
        if not 1 <= updates <= 261:
            raise ValueError('Invalid verified cursor')
    dev_done = 0
    for p in (root / 'dev_results').glob('epoch*.json'):
        data = sealed(p)
        if data['identity'] != identity or data['epoch'] not in (0, 1, 2) or p.name != 'epoch'+str(data['epoch'])+'.json':
            raise ValueError('Development identity mismatch')
        dev_done += 1
    selected = (root / 'selection.json').exists()
    if selected and (updates != 261 or dev_done != 3):
        raise ValueError('Premature selection')
    return {'updates': updates, 'dev_done': dev_done, 'exists': True,
            'selected': selected, 'checkpoint': str(checkpoint) if checkpoint else None,
            'identity_sha256': sha(root / 'identity.json')}


def validate_plan(plan):
    if plan['schema'] != 'paired_parallel_comparison_v1' or plan['seed'] != 17:
        raise ValueError('Unknown comparison')
    if sha(__file__) != plan['orchestrator_sha256']:
        raise ValueError('Orchestrator changed')
    for path, expected in plan['launch_files'].items():
        if sha(path) != expected:
            raise ValueError('Frozen launch implementation changed')
    expected_roles = {'B1', 'HT_original', 'HT_paired', 'HR_paired'}
    if {r['name'] for r in plan['roles']} != expected_roles or len(plan['roles']) != 4:
        raise ValueError('Four registered roles required')
    if sorted(x for lane in plan['lanes'].values() for x in lane) != sorted(expected_roles):
        raise ValueError('Every role must have exactly one reserved lane')
    common = []
    for role in plan['roles']:
        p = Path(role['profile']['path'])
        if sha(p) != role['profile']['sha256']:
            raise ValueError('Profile changed')
        m = json.loads(p.read_text())
        if m['status'] != 'passed_disposable_arm_profile' or m['complete_updates'] < 2 or not m['worst_window_passed'] or m['scientific_trained_artifact'] is not False:
            raise ValueError('Full measured profile missing')
        if m['arm'] != role['arm'] or m['training_runner_sha256'] != sha(S / 'scripts' / (role['runner'] + '.py')):
            raise ValueError('Runner/profile mismatch')
        common.append(tuple(m[k] for k in ('port_source_sha256', 'port_pins_sha256',
            'input_acceptance_sha256', 'input_contract_sha256', 'adapter_init_sha256')))
        role['measurement'] = m
    if len(set(common)) != 1:
        raise ValueError('Hardware/source/data/initialization differ between roles')
    return plan


def remaining_budget(plan):
    states = {}
    seconds = {}
    for role in plan['roles']:
        r = progress(role)
        states[role['name']] = r
        verified = O / 'exports_verified' / (role['name'] + '.json')
        if verified.exists():
            proof = json.loads(verified.read_text())
            if proof['plan_sha256'] != sha(O / 'plan.json') or proof['status'] != 'deep_export_verified' or not r['selected']:
                raise ValueError('Invalid completion proof')
            for path, expected in proof['files'].items():
                if sha(path) != expected:
                    raise ValueError('Export changed since validation')
            states[role['name']]['exported'] = True
            seconds[role['name']] = 0
            continue
        m = role['measurement']
        updates = 261 - r['updates']
        devs = (3 if role['arm'] == 'B1' else 4) - r['dev_done']
        measured = updates * m['max_update_seconds'] + max(0, devs) * m['full_dev_seconds']
        chunks = max(1, math.ceil(measured / 2700))
        seconds[role['name']] = 1.25 * (measured + chunks * m['load_seconds']) + 180 * chunks + 600
    lanes = {name: sum(seconds[x] for x in order) for name, order in plan['lanes'].items()}
    left = (datetime.fromisoformat(plan['deadline_utc']) - datetime.now(timezone.utc)).total_seconds()
    needed = max(lanes.values()) + 10800
    return {'states': states, 'role_seconds': seconds, 'lane_seconds': lanes,
            'remaining_seconds': left, 'required_seconds': needed, 'fits': needed <= left}


def job_state(job):
    if not job.isdigit():
        raise ValueError('Numeric Slurm job required')
    result = subprocess.check_output(['sacct', '-n', '-X', '-P', '-j', job,
        '--format=JobID,State,ExitCode'], text=True)
    rows = [line.split('|') for line in result.splitlines() if line]
    return next((row for row in rows if row[0] == job), None)


def run_role(args):
    plan = validate_plan(json.loads((O / 'plan.json').read_text()))
    role = next(r for r in plan['roles'] if r['name'] == args.role)
    receipt = O / 'attempts' / (args.role + '_' + os.environ['SLURM_JOB_ID'] + '_' + args.mode + '.json')
    if args.predecessor:
        state = job_state(args.predecessor)
        if state is None or state[1] in ACTIVE or state[1:3] != ['COMPLETED', '0:0']:
            raise ValueError('Predecessor is not a successful terminal allocation')
        prior = json.loads((O / 'attempts' / (args.role + '_' + args.predecessor + '_train.json')).read_text())
        expected_status = 'paused' if args.mode == 'train' else 'complete'
        if prior['plan_sha256'] != sha(O / 'plan.json') or prior['result']['status'] != expected_status:
            raise ValueError('Not a verified planned pause')
    wave = json.loads(Path(args.wave).read_text())
    if wave['plan_sha256'] != sha(O/'plan.json') or not any(t['role']==args.role and t['mode']==args.mode for t in wave['tasks']):
        raise ValueError('Role absent from admitted wave')
    budget = wave['budget']
    left=(datetime.fromisoformat(plan['deadline_utc'])-datetime.now(timezone.utc)).total_seconds()
    budget['fits']=budget['required_seconds'] <= left
    if progress(role) != budget['states'][args.role]:
        raise ValueError('Own checkpoint changed after terminal wave admission')
    save(O / 'budget_checks' / (os.environ['SLURM_JOB_ID'] + '_' + args.role + '.json'), budget)
    if not budget['fits']:
        raise ValueError('Remaining matched comparison and three-hour reserve do not fit')
    state = budget['states'][args.role]
    if args.mode == 'train' and state['exists'] != bool(args.predecessor):
        raise ValueError('Unexpected existing training output')
    if state['selected'] and args.mode == 'train':
        raise ValueError('Training already complete; export must be handled separately')
    if args.mode == 'export' and not state['selected']:
        raise ValueError('Cannot export an incomplete training role')
    paired = role['runner'] == 'paired_train_matched'
    contract = importlib.import_module('paired_train_contract' if paired else 'train_contract')
    runner = importlib.import_module(role['runner'])
    template = S / ('paired_grounding_v1/train_launch_template.json' if paired else 'audit/train_launch_template.json')
    config = json.loads(template.read_text())
    native = Path(plan['native_summary'])
    inputs = Path(plan['input_acceptance'])
    port = Path(args.port)
    shutil.copyfile(native.parent / 'runtime_pins.json', port / 'configs/runtime_pins.json')
    profile_file = O / 'role_profiles' / (args.role + '.json')
    config.update(deadline_utc=plan['deadline_utc'], port_root=str(port),
        port_pins_sha256=sha(port / 'configs/runtime_pins.json'),
        port_source_sha256=contract.source_digest(port),
        training_runner_sha256=sha(S / 'scripts' / (role['runner'] + '.py')),
        native_acceptance={'path': str(native), 'sha256': sha(native)},
        input_acceptance={'path': str(inputs), 'sha256': sha(inputs)},
        measured_profile={'path': str(profile_file), 'sha256': sha(profile_file)},
        output_root=str(O / 'runs' / args.role))
    config['budget']['wall_seconds'] = args.seconds
    from train_remap_inputs import remap
    config = remap(config, Path(args.local))
    # Native and complete-input gates remain the original validations. The
    # four-role parallel profile/budget contract above replaces only their
    # original two/three-arm sequential budget envelope.
    admitted = contract.validate(config, S, role['arm'], require_profile=False, require_training_budget=False)
    m = role['measurement']
    if (m['port_source_sha256'] != admitted['identity']['source'] or
            m['port_pins_sha256'] != admitted['identity']['pins'] or
            m['input_acceptance_sha256'] != config['input_acceptance']['sha256']):
        raise ValueError('Current runtime differs from measured role')
    if paired and m['paired_grounding'] != config['paired_grounding']:
        raise ValueError('Auxiliary differs from measured integration')
    admitted['profile'] = {'arms': {role['arm']: m}}
    save(O / 'configs' / (args.role + '_' + os.environ['SLURM_JOB_ID'] + '.json'), config)
    result = runner.run(config, role['arm'], admitted, resume=bool(args.predecessor), export=args.mode == 'export')
    if args.mode == 'export':
        from types import SimpleNamespace
        from replication_validation import validate_export
        destination = O / 'runs' / args.role / 'exports' / role['arm']
        training = O / 'runs' / args.role / role['arm']
        check = SimpleNamespace(adapter_dir=destination, training_run=training,
            original_training_run=str(training), arm=role['arm'],
            export_sha256=sha(destination/'export_report.json'))
        validate_export(check, admitted['pins'])
        files = {str(p):sha(p) for p in destination.rglob('*') if p.is_file()}
        files[str(training/'selection.json')] = sha(training/'selection.json')
        save(O/'exports_verified'/(args.role+'.json'), {'status':'deep_export_verified',
            'plan_sha256':sha(O/'plan.json'), 'files':files})
    save(receipt, {'role': args.role, 'plan_sha256': sha(O / 'plan.json'),
        'predecessor': args.predecessor, 'verified_start': state, 'result': result})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', required=True)
    ap.add_argument('--wave', required=True)
    ap.add_argument('--predecessor')
    ap.add_argument('--port', required=True)
    ap.add_argument('--local', required=True)
    ap.add_argument('--seconds', required=True, type=int)
    ap.add_argument('--mode', choices=['train', 'export'], default='train')
    run_role(ap.parse_args())
