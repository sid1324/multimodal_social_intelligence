"""Stream only this study's run artifacts to Delta; no local checkpoint copy.

Snapshots are usable only after a COMPLETE marker. Colab/SSH authentication
stays in the existing local clients; no credential is copied to either host.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CLI = str(ROOT/'.colab-bin/colab')
SSH = ['ssh', '-o', 'ConnectTimeout=15', '-o', 'BatchMode=yes', '-S',
       '/tmp/mml-delta-fnyaa02a/control', 'ssingh40@login.delta.ncsa.illinois.edu']
DEST = '/scratch/bjuv/ssingh40/mml_final_20261120/colab_checkpoints'
DEADLINE = datetime(2026, 11, 23, 5, 34, tzinfo=timezone.utc).timestamp()


def backup():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest = f'{DEST}/{stamp}'
    # Copy to a scoped, stable snapshot first: tar of live directories returns
    # status1 as checkpoint replacement changes directory mtimes during transfer.
    snapshot_code = '''
from pathlib import Path
import shutil, subprocess, tempfile
root = Path('/content/norms-study/final_study_20261120')
def ignore(directory, names):
    return [n for n in names if n.endswith('.tmp') or
            (Path(directory).name == 'colab_accept_v1' and n == 'checkpoint.pt')]
with tempfile.TemporaryDirectory(prefix='norms-backup-', dir='/content') as tmp:
    dest = Path(tmp) / 'final_study_20261120'
    dest.mkdir()
    for name in ('runs', 'scripts'):
        shutil.copytree(root / name, dest / name, ignore=ignore)
    (dest / 'audit').mkdir()
    shutil.copy2(root / 'audit/h1-profile-colab-a100-v1.json', dest / 'audit')
    subprocess.run(['tar', '-C', tmp, '-cf', '-', 'final_study_20261120'], check=True)
'''
    source = subprocess.Popen([CLI, 'ssh', '-s', 'norms-h1', '--',
                               'python3', '-c', snapshot_code], stdout=subprocess.PIPE)
    target = subprocess.Popen(SSH + [f'mkdir -p {dest} && tar -xf - -C {dest}'], stdin=source.stdout)
    source.stdout.close()
    try:
        dest_rc = target.wait(timeout=1200)
        source_rc = source.wait(timeout=30)
        if dest_rc or source_rc:
            raise RuntimeError(f'Incomplete transfer: source={source_rc}, destination={dest_rc}')
        subprocess.run(SSH + [f'touch {dest}/COMPLETE'], check=True, timeout=30)
    finally:
        for child in (source, target):
            if child.poll() is None:
                child.terminate()
    receipt = {'at': stamp, 'destination': dest, 'status': 'complete',
               'scope': 'study run artifacts, scripts and profile only'}
    with (ROOT/'audit/colab_backup_log.jsonl').open('a') as f:
        f.write(json.dumps(receipt)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--loop', action='store_true')
    args = ap.parse_args()
    while time.time() < DEADLINE:
        backup()
        if not args.loop:
            break
        next_backup = time.monotonic()+1800
        while time.monotonic() < next_backup and time.time() < DEADLINE:
            time.sleep(30)
