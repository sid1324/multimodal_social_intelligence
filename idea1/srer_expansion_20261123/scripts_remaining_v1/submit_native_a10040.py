"""Bounded, single-submitter handoff from inventory to disposable native checks.

Runs on the login node; no model imports or training. Scientific jobs are never
submitted here. A lock is retained on ambiguity to prevent duplicate submission.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
JOB = '24438986'


def main():
    receipt = ROOT / 'audit/native_submission_a10040.json'
    if receipt.exists():
        raise SystemExit('Submission receipt already exists; inspect it, do not duplicate')
    lock = ROOT / 'audit/native_submission_a10040.lock'
    lock.mkdir()
    deadline = time.monotonic() + 2400
    while time.monotonic() < deadline:
        result = subprocess.run(['sacct', '-j', JOB, '-n', '-X', '-P',
                                 '--format=JobID,State,ExitCode'],
                                check=True, text=True, capture_output=True)
        records = [line.split('|') for line in result.stdout.splitlines() if line]
        state = next((r[1:3] for r in records if r[0] == JOB), None)
        complete = ROOT / 'audit/srer_source_and_cache.tar.gz.COMPLETE'
        if state and state[0] not in ('PENDING', 'RUNNING', 'COMPLETING'):
            if state != ['COMPLETED', '0:0']:
                raise RuntimeError('Inventory failed; native checks not submitted: ' + str(state))
            if complete.exists():
                break
        time.sleep(15)
    else:
        raise RuntimeError('Bounded handoff timed out; inspect jobs and staging')
    inventory = [json.loads(line) for line in (ROOT / f'audit/gpu-check-local-{JOB}.log').read_text().splitlines()
                 if line.startswith('{')]
    assert len(inventory) == 1
    assert inventory[0]['status'] == 'inventory_and_bf16_backward_passed'
    assert 'A100' in inventory[0]['gpu'] and inventory[0]['vram_bytes'] >= 39_000_000_000
    manifest = json.loads((ROOT / 'audit/staging_manifest.json').read_text())
    assert complete.read_text().split()[0] == manifest['archive_sha256']
    archive = ROOT / 'audit/srer_source_and_cache.tar.gz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['archive_sha256']
    # Verify all recovered bytes once, independent of tar's return status.
    for relative, expected in manifest['files'].items():
        path = ROOT / 'recovered' / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    (ROOT / 'audit/recovered_files_verified_a10040.json').write_text(json.dumps({
        'status': 'all_recovered_file_hashes_verified', 'files': len(manifest['files']),
        'archive_sha256': manifest['archive_sha256']}, indent=2) + '\n')
    bundle = ROOT / 'audit/native_port_parallel.tar.gz'
    subprocess.run(['tar', '-xzf', str(bundle), '-C', str(ROOT)], check=True)
    script = ROOT / 'jobs/delta_native_acceptance_local.sbatch'
    subprocess.run(['bash', '-n', str(script)], check=True)
    receipt.write_text(json.dumps({'status': 'submission_in_progress_do_not_duplicate',
                                  'inventory_job': JOB}, indent=2) + '\n')
    submitted = subprocess.run(['sbatch', '--parsable', str(script)], text=True, capture_output=True)
    job_id = submitted.stdout.strip().split(';')[0]
    record = {'status': 'submitted' if submitted.returncode == 0 and job_id.isdigit() else 'submission_failed_or_ambiguous',
              'inventory_job': JOB, 'returncode': submitted.returncode,
              'stdout': submitted.stdout, 'stderr': submitted.stderr,
              'job_id': job_id if job_id.isdigit() else None,
              'scientific_training': False, 'purpose': 'disposable native SRER acceptance'}
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        (ROOT / 'audit/native_handoff_failure_a10040.json').write_text(json.dumps({
            'error_type': type(exc).__name__, 'error': str(exc),
            'instruction': 'Inspect existing receipts and live state; do not blindly retry.'}, indent=2) + '\n')
        raise
