"""Relocate immutable input bytes only; retain every scientific identity and gate."""
import argparse
import json
from pathlib import Path
from paired_train_contract import sha, validate

ROOT = Path(__file__).resolve().parents[1]


def remap(config, local):
    result = json.loads(json.dumps(config))
    images = local/'normlens_images'
    if not images.is_dir():
        raise ValueError('Staged images missing')
    result['data']['normlens_image_dir'] = str(images.resolve())
    for key in ['train_cache', 'dev_cache']:
        path = Path(config[key]['path'])
        if path.is_absolute():
            path = path.relative_to(ROOT)
        relative = path.relative_to('recovered')
        staged = local/'recovered'/relative
        if sha(staged) != config[key]['sha256']:
            raise ValueError('Staged cache index differs')
        if not (staged.parent/'records').is_dir():
            raise ValueError('Staged records missing')
        result[key]['path'] = str(staged.resolve())
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--local',required=True,type=Path)
    ap.add_argument('--arm',required=True)
    ap.add_argument('--mode',choices=['profile','train'],required=True)
    args=ap.parse_args()
    config=remap(json.loads(args.config.read_text()),args.local)
    validate(config,ROOT,args.arm,require_profile=args.mode=='train',require_training_budget=args.mode=='train')
    with args.output.open('x') as handle:
        json.dump(config,handle,indent=2)
    print(json.dumps({'status':'relocated_config_validated','config':str(args.output),
        'sha256':sha(args.output),'original_bound_config_sha256':sha(args.config),
        'note':'Original runner still checks every image/cache hash and serialized provenance'}),flush=True)


if __name__=='__main__':main()
