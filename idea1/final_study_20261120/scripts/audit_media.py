"""Extract supplied archives safely and fully decode videos; retain audit receipts."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MEDIA = DATA / 'media'
MEDIA.mkdir(exist_ok=True)
archives = []
for archive in sorted(DATA.glob('*_Videos.zip')):
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(f'CRC failure: {archive}: {bad}')
        for entry in bundle.infolist():
            target = (MEDIA / entry.filename).resolve()
            if not target.is_relative_to(MEDIA.resolve()):
                raise ValueError(f'Unsafe archive entry: {entry.filename}')
            if '__MACOSX' not in entry.filename and not entry.is_dir():
                bundle.extract(entry, MEDIA)
    archives.append({'path': str(archive.relative_to(ROOT)), 'bytes': archive.stat().st_size,
                     'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()})

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
def inspect(path):
    result = subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-i', str(path),
                             '-map', '0:v:0', '-map', '0:a?', '-f', 'null', '-'],
                            capture_output=True, text=True, timeout=180)
    return {'path': str(path.relative_to(MEDIA)), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'decode_ok': result.returncode == 0, 'errors': result.stderr[-2000:]}

paths = sorted(MEDIA.rglob('*.mp4'))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    clips = list(pool.map(inspect, paths))
rows = json.loads((DATA / 'benchmark.json').read_text())
mapping = {}
for row in rows:
    matches = [c['path'] for c in clips if c['path'].endswith('/' + row['video_file'])]
    mapping[row['item_id']] = matches
report = {'archives': archives, 'clips': clips, 'benchmark_mapping': mapping,
          'benchmark_rows': len(rows), 'uniquely_mapped_rows': sum(len(v) == 1 for v in mapping.values()),
          'decode_failures': sum(not c['decode_ok'] for c in clips)}
(ROOT / 'audit' / 'media_integrity.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k not in ('clips', 'benchmark_mapping')}, indent=2))
