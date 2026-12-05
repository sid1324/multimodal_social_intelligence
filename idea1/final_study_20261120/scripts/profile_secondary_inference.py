"""Time teacher-forced inference on the profile's fixed training inputs only.

No held-out examples, labels, generated answers or scientific scores are used.
This probe does not modify any evaluator or establish numerical invariance.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from PIL import Image
from grounded_norm_sft.runtime.model import load_model, load_processor, NativeForward, set_determinism
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import Serializer
from videonorms_runtime import VideoNormsSerializer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Probe receipt already exists')
    profile = json.loads(args.profile.read_text())
    assert profile['status'] == 'passed_forward_backward_only'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    hardware = dict(name=props.name, vram=props.total_memory, torch=torch.__version__,
                    cuda=torch.version.cuda, driver=subprocess.check_output(
                        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip())
    assert hardware == profile['hardware']
    env = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    assert env == profile['environment']
    report = dict(status='started', hardware=hardware, profile_sha256=sha(args.profile),
                  script_sha256=sha(__file__), measurements=[], scope='Training-input timing only')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        report['elapsed_seconds_including_imports'] = time.monotonic() - START
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2))
        os.replace(tmp, args.output)
    save()
    try:
        set_determinism()
        pins = profile['prospective_pins']
        processor, _ = load_processor(str(ROOT/'data/processor'), pins, require_pin=True)
        serializer = Serializer(processor)
        vp, _ = load_processor(str(ROOT/'data/processor'), pins, require_pin=True)
        configure_ego_processor(vp)
        video = VideoNormsSerializer(vp, visual_range=(512, 512), max_tokens=1280)
        selected = {m['source']: m for m in profile['measurements']}
        assert set(selected) == {'normbank', 'normlens', 'videonorms'}
        inputs = []
        for task in ('normbank', 'normlens', 'videonorms'):
            m = selected[task]
            manifest = (ROOT/'data/prepared/full_train.jsonl' if task == 'videonorms' else
                        PROJECT/f'private/prepare_{task}_v1/{task}_examples.jsonl')
            records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
            matches = [row for row in records if row.get('example_id', row.get('id')) == m['id']]
            assert len(matches) == 1
            row = matches[0]
            if task != 'videonorms':
                assert row['split'] == 'train'
            if task == 'normbank':
                ser = serializer.normbank(row['example_id'], row['setting'], row['behavior'], row['constraints'])
            elif task == 'normlens':
                path = ROOT/'data/normlens_images'/row['image']
                assert sha(path) in row['image_file_sha256s']
                with Image.open(path) as im:
                    ser = serializer.normlens(row['example_id'], row['action'], im.convert('RGB'), text_only=False)
            else:
                frames = json.loads((ROOT/'audit/frame_manifest.json').read_text())
                matching = [f for f in frames if f['clip_path'].endswith('/'+row['video_file'])]
                assert len(matching) == 1
                frame = matching[0]
                path = ROOT/frame['sheet_path']
                assert sha(path) == frame['sheet_sha256']
                with Image.open(path) as im:
                    ser = video.videonorms(row, im.convert('RGB'), condition='visual_text')
            assert len(ser.input_ids) == m['tokens']
            inputs.append((task, m, ser))
        model, _ = load_model(args.model_dir, pins)
        model, _ = apply_lora(model, 17)
        model.eval()
        native = NativeForward(model, 'cuda')
        for task, m, ser in inputs:
            for repeat in range(5):
                torch.cuda.synchronize()
                start = time.monotonic()
                logits = native(ser, grad=False)
                torch.cuda.synchronize()
                seconds = time.monotonic() - start
                assert torch.isfinite(logits).all()
                report['measurements'].append(dict(source=task, id=m['id'], tokens=m['tokens'],
                                                   repeat=repeat, seconds=seconds))
                save()
        report['status'] = 'passed_inference_timing_only'
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
