"""Fixed pre-prediction visual similarity screen; candidates require review.

Requires the complete new H1 Ego400 manifest. NormLens uses frozen raw-image
pHashes versus raw Ego frames. VideoNorms uses actual input tiles versus Ego
tiles (both include letterboxing); no cross-comparison of unlike hash views.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def tile_hashes(path):
    with Image.open(path) as img:
        img = img.convert('RGB')
        if img.size != (1024,512):
            raise ValueError('Expected4x2 grid of256px tiles')
        values = []
        for j in range(8):
            x,y = j%4*256,j//4*256
            tile = img.crop((x,y,x+256,y+256))
            values.append({'phash':str(imagehash.phash(tile,hash_size=8,highfreq_factor=4)),
                           'std':float(np.asarray(tile.convert('L')).std())})
        return values

def main():
    path = ROOT / 'audit/ego_media_manifest.json'
    ego = json.loads(path.read_text())
    if ego['status'] != 'complete' or ego['verified'] != 400 or len(ego['entries']) != 400:
        raise ValueError('Full400 verified cohort required; no partial-cohort audit')
    nl_path = PROJECT / 'private/prepare_normlens_v1/normlens_examples.jsonl'
    assert hashlib.sha256(nl_path.read_bytes()).hexdigest() == '2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f'
    nl = {r['rgb_sha256']:r for r in read(nl_path) if r['split']=='train'}
    vn_paths = {r['video_file'] for r in read(ROOT/'data/prepared/full_train.jsonl')}
    all_frames = json.loads((ROOT/'audit/frame_manifest.json').read_text())
    vn = [r for r in all_frames if any(r['clip_path'].endswith('/'+p) for p in vn_paths)]
    assert len(vn)==len(vn_paths)
    ego_tiles = {r['id']:tile_hashes(ROOT/r['sheet_path']) for r in ego['entries']}
    vn_tiles = {r['clip_path']:tile_hashes(ROOT/r['sheet_path']) for r in vn}
    nl_candidates, vn_candidates = [], []
    for item in ego['entries']:
        eid = item['id']
        for key, row in nl.items():
            matches = [(k,(int(h,16)^int(row['phash'],16)).bit_count())
                       for k,h in enumerate(item['frame_phash'])]
            close = [(k,d) for k,d in matches if d<=4]
            if close:
                nl_candidates.append({'ego_id':eid,'normlens_rgb_sha256':key,
                                      'normlens_image':row['image'],'frame_distance_pairs':close})
        for clip, hashes in vn_tiles.items():
            pairs = [(a,b) for a,x in enumerate(ego_tiles[eid]) for b,y in enumerate(hashes)
                     if x['std']>15 and y['std']>15 and (int(x['phash'],16)^int(y['phash'],16)).bit_count()<=4]
            if len({a for a,b in pairs})>=2 and len({b for a,b in pairs})>=2:
                vn_candidates.append({'ego_id':eid,'videonorms_clip':clip,'matched_frames':pairs})
    result = {'status':'screen_complete_manual_review_required' if nl_candidates or vn_candidates else 'screen_complete_no_candidates',
              'rules':{'NL_Ego':'raw pHash Hamming<=4 for any frame',
                       'VN_Ego':'input-tile pHash Hamming<=4 on at least two frames each; grayscale std>15'},
              'counts':{'ego_items':400,'normlens_training_unique_images':len(nl),
                        'videonorms_training_clips':len(vn)},
              'normlens_candidates':nl_candidates,'videonorms_candidates':vn_candidates,
              'ego_manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'limitation':'Sparse perceptual-hash screening cannot prove no shared footage or pretraining contamination.'}
    (ROOT/'audit/cross_dataset_visual.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'status':result['status'],'counts':result['counts'],
                      'normlens_candidates':len(nl_candidates),'videonorms_candidates':len(vn_candidates)}))

if __name__ == '__main__':main()
