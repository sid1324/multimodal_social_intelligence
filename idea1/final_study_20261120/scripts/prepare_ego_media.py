"""Rebuild fixed Ego400 sheets from individually verified temporary downloads.

No source substitution, no raw-video accumulation, no missing-item exclusion.
Decoder inventory is recorded; production acceptance requires its pin check.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
import ssl
import certifi
import argparse
import platform

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.data.egonormia import build_sheet, frame_indices, decoder_inventory
from grounded_norm_sft.data.images import phash_int
from grounded_norm_sft.hashing import rgb_identity_hash
import av
import PIL

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def decode(path):
    # Two streaming passes keep memory bounded without changing frame selection.
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 1
        n = sum(1 for _ in container.decode(video=0))
    if not n:
        raise ValueError('Zero decoded frames')
    indices = frame_indices(n)
    selected = {}
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 1
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in indices:
                selected[idx] = frame.to_image().convert('RGB')
    frames = [selected[i] for i in indices]
    return frames, indices, n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--new-h1-protocol', action='store_true')
    args = parser.parse_args()
    receipt_path = PROJECT / 'private/egonormia_download_receipt_v1.json'
    receipt = json.loads(receipt_path.read_text())
    assert receipt['media_revision'] == '2937df7fa96d8515417e7b5122fbf8eaeeaeee86'
    entries = receipt['entries']
    assert len(entries) == len({r['id'] for r in entries}) == 400
    historical_path = PROJECT / 'provenance/ego_sheet_manifest/ego-sheets-full400-44a7b0eff98e8f6d.jsonl'
    historical = {r['id']:r for r in map(json.loads, historical_path.read_text().splitlines())}
    assert set(historical) == {r['id'] for r in entries}
    decoded_history = json.loads((PROJECT / 'provenance/psc_full400_decode_49602555.json').read_text())
    historical_frames = {r['id']:r for r in decoded_history['entries']}
    inventory = json.loads(json.dumps({**decoder_inventory(), 'Pillow': PIL.__version__,
                                      'platform': platform.platform(), 'machine': platform.machine(),
                                      'thread_count': 1}))
    expected = {'avutil': [60,26,102], 'avcodec': [62,28,102], 'avformat': [62,12,102],
                'avdevice': [62,3,102], 'avfilter': [11,14,102], 'swscale': [9,5,102],
                'swresample': [6,3,102]}
    actual = {k.removeprefix('lib'):list(v) for k,v in inventory['ffmpeg'].items()}
    inventory['matches_historical_pin'] = (av.__version__ == '18.1.0' and PIL.__version__ == '13.0.0'
                                            and actual == expected)
    # Different decoder versions must not masquerade as the historical input.
    if not inventory['matches_historical_pin']:
        (ROOT / 'audit/ego_decoder_mismatch.json').write_text(json.dumps(inventory, indent=2))
        raise ValueError('Historical decoder pin mismatch; explicit amendment required')
    protocol = 'ego_h1_local_decode_v1' if args.new_h1_protocol else 'historical_exact_recovery'
    out = ROOT / ('data/ego_sheets_h1_local_v1' if args.new_h1_protocol else 'data/ego_sheets')
    out.mkdir(exist_ok=True)
    results = []
    for index, entry in enumerate(entries):
        eid = entry['id']
        sheet_path, record_path = out / f'{eid}.png', out / f'{eid}.json'
        if record_path.exists():
            old = json.loads(record_path.read_text())
            if (old['source_sha256'] != entry['expected_lfs_sha256'] or
                    old['sheet_sha256'] != sha(sheet_path) or old['decoder'] != inventory or
                    old['protocol'] != protocol or
                    (not args.new_h1_protocol and old['sheet_sha256'] != historical[eid]['sheet_sha256'])):
                raise ValueError('Cached sheet provenance mismatch')
            results.append(old)
            continue
        if shutil.disk_usage(ROOT).free < max(500_000_000, 2*entry['expected_lfs_size']):
            raise ValueError('Insufficient free space for bounded temporary download')
        with tempfile.TemporaryDirectory(prefix='ego_media_', dir=ROOT / 'data') as td:
            path = Path(td) / 'video_prev.mp4'
            url = f"https://huggingface.co/datasets/{receipt['repo']}/resolve/{receipt['media_revision']}/{entry['path']}"
            with urllib.request.urlopen(url, timeout=90, context=ssl.create_default_context(cafile=certifi.where())) as response, path.open('wb') as target:
                shutil.copyfileobj(response, target, length=1024*1024)
            if path.stat().st_size != entry['expected_lfs_size'] or sha(path) != entry['expected_lfs_sha256']:
                raise ValueError(f'Pinned media content mismatch: {eid}')
            frames, indices, count = decode(path)
            if (indices != historical_frames[eid]['frame_indices'] or
                    count != historical_frames[eid]['decoded_frames'] or
                    [list(f.size) for f in frames] != historical_frames[eid]['frame_sizes']):
                raise ValueError(f'Frame selection/geometry mismatch: {eid}')
            sheet = build_sheet(frames)
            sheet.save(sheet_path, format='PNG')
            if not args.new_h1_protocol and sha(sheet_path) != historical[eid]['sheet_sha256']:
                raise ValueError(f'Rebuilt sheet differs from historical sealed file: {eid}')
            rec = {'id': eid, 'source_sha256': entry['expected_lfs_sha256'],
                   'protocol': protocol,
                   'source_bytes': entry['expected_lfs_size'], 'source_revision': receipt['media_revision'],
                   'total_frames': count, 'frame_indices': indices,
                   'frame_rgb_sha256': [rgb_identity_hash(f.width,f.height,f.tobytes()) for f in frames],
                   'frame_phash': [f'{phash_int(f):016x}' for f in frames],
                   'sheet_path': str(sheet_path.relative_to(ROOT)), 'sheet_sha256': sha(sheet_path),
                   'historical_png_match': sha(sheet_path) == historical[eid]['sheet_sha256'],
                   'historical_sheet_rgb_match': rgb_identity_hash(sheet.width,sheet.height,sheet.tobytes()) == historical_frames[eid]['sheet_rgb_identity'],
                   'decoder': inventory, 'status': 'verified'}
            record_path.write_text(json.dumps(rec, indent=2))
            results.append(rec)
        progress = {'status':'complete' if len(results)==400 else 'incomplete',
                    'verified':len(results), 'expected':400, 'receipt_sha256':sha(receipt_path),
                    'decoder':inventory, 'entries':results}
        (ROOT / 'audit/ego_media_progress.json').write_text(json.dumps(progress, indent=2))
        print(f'{index+1}/400 verified {eid}', flush=True)
    assert len(results) == 400
    (ROOT / 'audit/ego_media_manifest.json').write_text(json.dumps({
        'status':'complete', 'verified':400, 'decoder':inventory,
        'receipt_sha256':sha(receipt_path), 'entries':results}, indent=2))

if __name__ == '__main__': main()
