"""Restore only frozen-manifest image files from the pinned public archive."""
import hashlib
import json
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile
import certifi
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0,str(PROJECT/'src'))
from grounded_norm_sft.hashing import rgb_identity_hash

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    manifest = PROJECT/'private/prepare_normlens_v1/normlens_examples.jsonl'
    assert sha(manifest)=='2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    wanted = {}
    for r in rows:
        name = r['image']
        assert Path(name).name==name
        wanted[name] = {'file_hashes':r['image_file_sha256s'],'rgb_hash':r['rgb_sha256']}
    out = ROOT/'data/normlens_images'
    out.mkdir(exist_ok=True)
    archive_hash='b92f190bca09b748f97a94b2fe058908a93fa3e4ca0025d90f324cd0ed08eba7'
    url='https://media.githubusercontent.com/media/wade3han/normlens/2663c3240ac2f325950f5b4fe36ae196ed4d46be/normlens_dataset.zip'
    if shutil.disk_usage(ROOT).free < 1_200_000_000:raise ValueError('Insufficient disk reserve')
    records=[]
    with tempfile.TemporaryDirectory(prefix='normlens_restore_',dir=ROOT/'data') as td:
        archive_path=Path(td)/'dataset.zip'
        with urllib.request.urlopen(url,timeout=90,context=ssl.create_default_context(cafile=certifi.where())) as source,archive_path.open('wb') as target:
            shutil.copyfileobj(source,target,1024*1024)
        if sha(archive_path)!=archive_hash:raise ValueError('Archive hash mismatch')
        with zipfile.ZipFile(archive_path) as archive:
            members={}
            for member in archive.infolist():
                basename=Path(member.filename).name
                if basename in wanted:
                    if basename in members:raise ValueError('Ambiguous image basename in archive')
                    members[basename]=member
            if set(members)!=set(wanted):raise ValueError('Missing images in pinned archive')
            for name,expected in wanted.items():
                path=out/name
                data=archive.read(members[name])
                digest=hashlib.sha256(data).hexdigest()
                if digest not in expected['file_hashes']:raise ValueError('Image bytes mismatch: '+name)
                if path.exists() and sha(path)!=digest:raise ValueError('Existing image differs: '+name)
                if not path.exists():path.write_bytes(data)
                with Image.open(path) as source:
                    im=source.convert('RGB')
                    rgb=rgb_identity_hash(im.width,im.height,im.tobytes())
                records.append({'image':name,'sha256':digest,'rgb_sha256':rgb,
                                'historical_rgb_match':rgb==expected['rgb_hash']})
    result={'status':'complete','images':len(records),'archive_sha256':archive_hash,
            'historical_rgb_matches':sum(r['historical_rgb_match'] for r in records),'entries':records}
    (ROOT/'audit/normlens_image_restore.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='entries'}))

if __name__=='__main__':main()
