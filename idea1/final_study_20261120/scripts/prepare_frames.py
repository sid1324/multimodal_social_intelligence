"""Cache eight midpoint frames per clip for overlap inspection and frame-based inputs.

This does not claim equivalence to native video or acoustic input. No labels or
evidence annotations influence frame selection. Receipts record exact seeks.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from PIL import Image
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT/'data/media'
OUT = ROOT/'data/frame_sheets'
OUT.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
clips = json.loads((ROOT/'audit/media_integrity.json').read_text())['clips']

def process(clip):
    key = clip['sha256']
    receipt_path = OUT/(key+'.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        sheet_path = OUT/(key+'.jpg')
        if sheet_path.exists() and hashlib.sha256(sheet_path.read_bytes()).hexdigest()==receipt['sheet_sha256']:
            return receipt
    path = MEDIA/clip['path']
    probe = subprocess.run([FFMPEG,'-hide_banner','-i',str(path)],capture_output=True,text=True,timeout=30)
    match = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)',probe.stderr)
    if not match:
        raise ValueError(f'Cannot determine duration: {path}')
    hours, minutes, seconds = map(float,match.groups())
    duration = hours*3600+minutes*60+seconds
    times = [(i+.5)*duration/8 for i in range(8)]
    sheet = Image.new('RGB',(1024,512))
    hashes, contrasts = [], []
    for i,t in enumerate(times):
        command = [FFMPEG,'-v','error','-ss',f'{t:.6f}','-i',str(path),'-frames:v','1',
                   '-vf','scale=256:256:force_original_aspect_ratio=decrease,pad=256:256:(ow-iw)/2:(oh-ih)/2',
                   '-f','rawvideo','-pix_fmt','rgb24','pipe:1']
        result = subprocess.run(command,capture_output=True,timeout=45,check=True)
        if len(result.stdout)!=256*256*3:
            raise ValueError(f'Missing frame at {t}: {path}')
        frame = Image.frombytes('RGB',(256,256),result.stdout)
        sheet.paste(frame,((i%4)*256,(i//4)*256))
        small = np.asarray(frame.convert('L').resize((9,8)),dtype=np.int16)
        bits = (small[:,1:]>small[:,:-1]).flatten()
        hashes.append(f'{int.from_bytes(np.packbits(bits).tobytes(),"big"):016x}')
        contrasts.append(float(small.std()))
    sheet_path=OUT/(key+'.jpg')
    sheet.save(sheet_path,quality=95)
    receipt={'clip_path':clip['path'],'clip_sha256':key,'duration_seconds':duration,
             'frame_times_seconds':times,'sheet_path':str(sheet_path.relative_to(ROOT)),
             'sheet_sha256':hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
             'frame_dhashes':hashes,'frame_contrast':contrasts,
             'representation':'8 midpoint frames; 4x2 grid; 256px letterboxed cells; no audio'}
    receipt_path.write_text(json.dumps(receipt,indent=2))
    return receipt

with ThreadPoolExecutor(max_workers=4) as executor:
    records=list(executor.map(process,clips))
(ROOT/'audit/frame_manifest.json').write_text(json.dumps(records,indent=2))
print(json.dumps({'cached_clips':len(records),'status':'complete'}))
