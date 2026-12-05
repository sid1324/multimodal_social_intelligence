"""Immutable training-only inputs for the restored curriculum comparison."""
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.runtime.model import load_processor
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import Serializer
from videonorms_runtime import VideoNormsSerializer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class H1Inputs:
    def __init__(self, pins, schedule_path):
        identity = json.loads((ROOT / 'audit/reverse_schedule_identity.json').read_text())
        matches = [r for r in identity['schedules'] if ROOT / r['path'] == Path(schedule_path)]
        if len(matches) != 1 or sha(schedule_path) != matches[0]['sha256']:
            raise ValueError('Schedule differs from paired preparation receipt')
        for rel, digest in identity['input_hashes'].items():
            if sha(ROOT.parent / rel) != digest:
                raise ValueError(f'Input manifest changed: {rel}')
        self.schedule = json.loads(Path(schedule_path).read_text())
        selected = {task: set() for task in ('normbank', 'normlens', 'videonorms')}
        for unit in self.schedule['units']:
            selected[unit['task']].update(unit['ids'])
        self.inputs = {task: {} for task in selected}
        self.targets = {task: {} for task in selected}
        self.images = {}
        frames = json.loads((ROOT / 'audit/frame_manifest.json').read_text())
        paths = {'normbank': PROJECT / 'private/prepare_normbank_v1/normbank_examples.jsonl',
                 'normlens': PROJECT / 'private/prepare_normlens_v1/normlens_examples.jsonl',
                 'videonorms': ROOT / 'data/prepared/full_train.jsonl'}
        for task, path in paths.items():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                key = r['id'] if task == 'videonorms' else r['example_id']
                if key not in selected[task]:
                    continue
                if r['split'] != 'train' or key in self.inputs[task]:
                    raise ValueError('Nontrain or duplicate input')
                if task == 'normbank':
                    inp = {k: r[k] for k in ('example_id', 'setting', 'behavior', 'constraints')}
                    q = r['label_probs']
                elif task == 'normlens':
                    inp = {k: r[k] for k in ('example_id', 'action')}
                    image = ROOT / 'data/normlens_images' / r['image']
                    if sha(image) not in r['image_file_sha256s']:
                        raise ValueError('NormLens image changed')
                    self.images[(task, key)] = image
                    q = r['vote_probs']
                else:
                    inp = {k: r[k] for k in ('id', 'input', 'specific_norm')}
                    matched = [f for f in frames if f['clip_path'].endswith('/' + r['video_file'])]
                    if len(matched) != 1:
                        raise ValueError('Nonunique frame mapping')
                    image = ROOT / matched[0]['sheet_path']
                    if sha(image) != matched[0]['sheet_sha256']:
                        raise ValueError('VideoNorms frame sheet changed')
                    self.images[(task, key)] = image
                    q = r['vote_probs']
                self.inputs[task][key] = inp
                self.targets[task][key] = q
            if set(self.inputs[task]) != selected[task]:
                raise ValueError(f'Missing source inputs: {task}')
        processor, _ = load_processor(str(ROOT / 'data/processor'), pins, require_pin=True)
        self.standard = Serializer(processor)
        vp, _ = load_processor(str(ROOT / 'data/processor'), pins, require_pin=True)
        configure_ego_processor(vp)
        self.video = VideoNormsSerializer(vp, visual_range=(512, 512), max_tokens=1280)
        self.contract = {'input_hashes': identity['input_hashes'],
                         'frame_manifest': sha(ROOT / 'audit/frame_manifest.json'),
                         'schedule': sha(schedule_path)}

    def serialize(self, task, row):
        if task == 'normbank':
            return self.standard.normbank(row['example_id'], row['setting'], row['behavior'], row['constraints'])
        key = row['id'] if task == 'videonorms' else row['example_id']
        with Image.open(self.images[(task, key)]) as image:
            image = image.convert('RGB')
            if task == 'normlens':
                return self.standard.normlens(key, row['action'], image, text_only=False)
            if task == 'videonorms':
                return self.video.videonorms(row, image, condition='visual_text')
        raise ValueError('Unknown source')
