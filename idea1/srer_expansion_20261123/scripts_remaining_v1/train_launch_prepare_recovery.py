"""Fail-closed admission for dependent matched main jobs; never submits jobs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from train_contract import sha
from train_merge_profiles import merge

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = {'PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'RESIZING'}


def terminal_job(job, successful=False):
    if not job or any(c not in '0123456789_' for c in job):
        raise ValueError('Explicit numeric Slurm job identity required')
    result = subprocess.run(['sacct', '-j', job, '-n', '-X', '-P', '--format=JobID,State,ExitCode'],
                            check=True, capture_output=True, text=True)
    rows = [line.split('|') for line in result.stdout.splitlines() if line]
    row = next((row for row in rows if row[0] == job), None)
    if row is None or row[1].split('+')[0] in ACTIVE:
        raise ValueError('Job is not terminal-verified: '+job)
    if successful and row[1:3] != ['COMPLETED', '0:0']:
        raise ValueError('Required profile job did not succeed: '+repr(row))
    return row


def shared_merge(paths, destination):
    """Atomically publish immutable deterministic bytes; concurrent arms compare bytes."""
    payload = (json.dumps(merge(paths), indent=2)+'\n').encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.profile-merge-', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            pass
        if destination.read_bytes() != payload:
            raise ValueError('Previously published matched profile differs; refusing rebinding')
    finally:
        os.unlink(temporary)
    return destination


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile-job', required=True)
    ap.add_argument('--hr-profile-job', required=True)
    ap.add_argument('--ht-profile-job', required=True)
    ap.add_argument('--local-inputs', required=True, type=Path)
    ap.add_argument('--native-summary', required=True, type=Path)
    ap.add_argument('--input-acceptance', required=True, type=Path)
    ap.add_argument('--port-root', required=True, type=Path)
    ap.add_argument('--arm', required=True, choices=['B1', 'H-T', 'H-R'])
    ap.add_argument('--job-seconds', required=True, type=int)
    ap.add_argument('--elapsed-seconds', required=True, type=int)
    ap.add_argument('--resume-job')
    args = ap.parse_args()
    profile_state = {args.profile_job: terminal_job(args.profile_job),
                     args.ht_profile_job: terminal_job(args.ht_profile_job, successful=True),
                     args.hr_profile_job: terminal_job(args.hr_profile_job, successful=True)}
    tier = args.native_summary.resolve().parent.name
    output = ROOT/'runs'/('matched_'+tier)/'seed17'
    candidates = []
    for arm in ['B1', 'H-T', 'H-R']:
        profile_job = {'B1': args.profile_job, 'H-T': args.ht_profile_job, 'H-R': args.hr_profile_job}[arm]
        config_path = ROOT/'runs/profile_configs'/f'{tier}_{arm}_{profile_job}.json'
        config = json.loads(config_path.read_text())
        if (Path(config['output_root']).resolve() != output.resolve()
                or config['native_acceptance']['sha256'] != sha(args.native_summary)
                or config['input_acceptance']['sha256'] != sha(args.input_acceptance)):
            raise ValueError('Profile job config does not bind the supplied evidence/output')
        # No latest/best selection: a repeated profile requires explicit investigation.
        paths = sorted((output/'profiles').glob(arm+'_*/profile.json'))
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one completed {arm} profile, found {len(paths)}')
        data = json.loads(paths[0].read_text())
        for field in ['port_source_sha256', 'port_pins_sha256', 'training_runner_sha256']:
            if data[field] != config[field]:
                raise ValueError('Profile differs from job config: '+field)
        if data['input_acceptance_sha256'] != config['input_acceptance']['sha256']:
            raise ValueError('Profile input receipt mismatch')
        candidates.append(paths[0])
    merged = shared_merge(candidates, output/'matched_profile_3arms.json')
    arm_root = output/args.arm
    predecessor = None
    if args.resume_job:
        predecessor = terminal_job(args.resume_job)
        prior_receipt = output/'launch_receipts'/f'{args.resume_job}.json'
        previous = json.loads(prior_receipt.read_text())
        if previous['arm'] != args.arm or previous['matched_profile_sha256'] != sha(merged):
            raise ValueError('Resume predecessor arm/evidence differs')
        if not (arm_root/'identity.json').is_file() or not (arm_root/'checkpoints').is_dir():
            raise ValueError('Explicit resume requires existing identity and checkpoints')
    elif arm_root.exists():
        raise ValueError('Arm already exists; terminal-verified explicit resume required')
    array = os.environ.get('SLURM_ARRAY_JOB_ID')
    job = (array+'_'+os.environ['SLURM_ARRAY_TASK_ID']) if array else os.environ['SLURM_JOB_ID']
    template = json.loads((ROOT/'audit/train_launch_template.json').read_text())
    remaining = (datetime.fromisoformat(template['deadline_utc'])-datetime.now(timezone.utc)).total_seconds()
    reserve = template['budget']['evaluation_and_report_reserve_seconds']
    wall = int(min(args.job_seconds-args.elapsed_seconds-180, remaining-reserve-180))
    if wall < 300:
        raise ValueError('Insufficient bounded training time before report/evaluation reserve')
    config = ROOT/'runs/train_configs'/f'{tier}_{args.arm}_{job}.json'
    # Per-arm immutable claim prevents two main processes writing the same checkpoint tree.
    # A resume uses a new claim only after proving the preceding job is terminal.
    claim = output/'launch_claims'/(args.arm+'_'+(args.resume_job or 'initial'))
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.mkdir()
    subprocess.run([sys.executable, str(ROOT/'scripts/train_bind_config.py'),
        '--native-summary', str(args.native_summary), '--input-acceptance', str(args.input_acceptance),
        '--profile', str(merged), '--port-root', str(args.port_root), '--output-root', str(output),
        '--config', str(config)+'.bound.json', '--arm', args.arm, '--mode', 'train', '--wall-seconds', str(wall),
        '--planned-arms', 'B1', 'H-T', 'H-R'], check=True)
    subprocess.run([sys.executable, str(ROOT/'scripts/train_remap_inputs.py'),
        '--config', str(config)+'.bound.json', '--output', str(config),
        '--local', str(args.local_inputs), '--arm', args.arm, '--mode', 'train'], check=True)
    receipt = {'status':'admitted_main_training_launch', 'job_id':job, 'arm':args.arm,
        'profile_job_state':profile_state, 'matched_profile_path':str(merged),
        'matched_profile_sha256':sha(merged), 'config':str(config), 'config_sha256':sha(config),
        'resume_predecessor':predecessor, 'wall_seconds':wall,
        'scientific_results_available':False}
    destination = output/'launch_receipts'/f'{job}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as handle:
        json.dump(receipt, handle, indent=2)
    command = [sys.executable, '-u', str(ROOT/'scripts/train_matched.py'),
               '--config', str(config), '--arm', args.arm, '--mode', 'train']
    if args.resume_job:
        command.append('--resume')
    print(json.dumps(receipt), flush=True)
    os.execvp('timeout', ['timeout', '--signal=TERM', '--kill-after=30s', str(wall+60), *command])


if __name__ == '__main__':
    main()
