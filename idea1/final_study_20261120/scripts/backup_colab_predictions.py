"""Back up scoped write-once evaluation artifacts through a selected transport."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CLI = str(ROOT / '.colab-bin/colab')
SSH = ['ssh', '-o', 'ConnectTimeout=15', '-o', 'BatchMode=yes', '-S',
       '/tmp/mml-delta-fnyaa02a/control', 'ssingh40@login.delta.ncsa.illinois.edu']
DEST = '/scratch/bjuv/ssingh40/mml_final_20261120/colab_prediction_backups'
DEADLINE = datetime(2026, 11, 23, 5, 34, tzinfo=timezone.utc).timestamp()


def backup(transport='notebook'):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    remote_archive = f'/content/norms-predictions-{stamp}.tar.gz'
    code = '''
import hashlib, json, shutil, tarfile, tempfile
from pathlib import Path
root = Path('/content/norms-study/final_study_20261120')
archive = Path(ARCHIVE)
copied = 0
with tempfile.TemporaryDirectory(prefix='norms-prediction-snapshot-', dir='/content') as tmp:
    dest = Path(tmp)
    for run in sorted((root/'runs').glob('colab_ego_*')):
        for source in sorted(run.rglob('*')):
            if not source.is_file() or source.suffix not in ('.json', '.jsonl'):
                continue
            side = source.with_name(source.name+'.sha256')
            if not side.exists():
                continue  # A write-once artifact may still be finishing its sidecar.
            data = source.read_bytes()
            assert hashlib.sha256(data).hexdigest() == side.read_text().split()[0], source
            target = dest/'final_study_20261120'/source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            shutil.copy2(side, target.with_name(target.name+'.sha256'))
            copied += 1
    assert copied > 0, 'No verified prediction artifacts to back up'
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(dest/'final_study_20261120', arcname='final_study_20261120')
assert archive.stat().st_size < 100*1024*1024, 'Unexpected prediction archive size'
print(json.dumps({'archive':str(archive), 'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                  'bytes':archive.stat().st_size, 'verified_artifacts':copied}))
'''.replace('ARCHIVE', repr(remote_archive))
    with tempfile.TemporaryDirectory(prefix='norms-prediction-backup-') as tmp:
        script = Path(tmp)/'snapshot.py'
        script.write_text(code)
        if transport == 'ssh':
            remote_script = f'/content/norms-prediction-snapshot-{stamp}.py'
            subprocess.run([CLI, 'upload', '-s', 'norms-h1', str(script), remote_script],
                           check=True, capture_output=True, text=True, timeout=120)
            command = [CLI, 'ssh', '-s', 'norms-h1', '--', 'python', remote_script]
        else:
            command = [CLI, 'exec', '-s', 'norms-h1', '-f', str(script), '--timeout', '90']
        result = subprocess.run(command, check=True, capture_output=True,
                                text=True, timeout=120)
        metadata = json.loads(result.stdout.strip())
        local = Path(tmp)/'artifacts.tar.gz'
        subprocess.run([CLI, 'download', '-s', 'norms-h1', remote_archive, str(local)],
                       check=True, capture_output=True, text=True, timeout=180)
        assert hashlib.sha256(local.read_bytes()).hexdigest() == metadata['sha256']
        destination = f'{DEST}/{stamp}'
        subprocess.run(SSH + ['mkdir -p '+shlex.quote(destination)], check=True, timeout=30)
        subprocess.run(['scp', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                        '-o', 'ControlPath=/tmp/mml-delta-fnyaa02a/control', str(local),
                        'ssingh40@login.delta.ncsa.illinois.edu:'+destination+'/artifacts.tar.gz'],
                       check=True, timeout=180)
        verify = '''import hashlib,tarfile,json
from pathlib import Path
p=Path(DESTINATION)
archive=p/'artifacts.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED
with tarfile.open(archive,'r:gz') as tar:
 for member in tar:
  if member.isfile():
   with tar.extractfile(member) as f:
    while f.read(1024*1024):pass
(p/'COMPLETE').write_text(EXPECTED+'\\n')
print('VERIFIED_COMPLETE')
'''.replace('DESTINATION', repr(destination)).replace('EXPECTED', repr(metadata['sha256']))
        subprocess.run(SSH + ['python3 -c '+shlex.quote(verify)], check=True, timeout=90)
    receipt = dict(metadata, at=stamp, destination=destination, status='complete', transport=transport,
                   scope='Verified write-once colab_ego prediction artifacts only; no checkpoints or credentials')
    with (ROOT/'audit/colab_prediction_backup_log.jsonl').open('a') as f:
        f.write(json.dumps(receipt)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--loop', action='store_true')
    parser.add_argument('--transport', choices=['notebook', 'ssh'], default='notebook')
    args = parser.parse_args()
    while time.time() < DEADLINE:
        delay = 1800
        try:
            backup(args.transport)
        except Exception as exc:
            print(json.dumps({'status':'backup_failed', 'error':repr(exc)}), flush=True)
            if not args.loop:
                raise
            delay = 60
        if not args.loop:
            break
        end = min(time.time()+delay, DEADLINE)
        while time.time() < end:
            time.sleep(min(30, max(0, end-time.time())))
