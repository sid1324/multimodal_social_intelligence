"""Prospective H1 hardware acceptance; train inputs only, adapters discarded.

Allows A100/H100/H200 with >=39GB as a separately recorded hardware amendment.
Historical hardware and authorization envelopes are not changed or reused.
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

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT / 'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from PIL import Image
from grounded_norm_sft.runtime.model import (load_model, load_processor, NativeForward,
    set_train_mode, set_determinism)
from grounded_norm_sft.runtime.pins import load_pins
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.objective import vote_ce
from videonorms_runtime import VideoNormsSerializer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError('Receipt already exists')
    report = {'status': 'started', 'scope': 'H1 train-only GPU acceptance, not experiment results',
              'hardware_amendment': 'h1_a100_h100_h200_v1', 'script_sha256': sha(__file__),
              'measurements': []}
    def save():
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2))
        os.replace(tmp, output)
    save()
    try:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        props = torch.cuda.get_device_properties(0)
        assert any(s in props.name for s in ('A100', 'H100', 'H200'))
        assert props.total_memory >= 39_000_000_000
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                          '--format=csv,noheader'], text=True).strip()
        env = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
        report.update(hardware={'name': props.name, 'vram': props.total_memory,
            'driver': driver, 'torch': torch.__version__, 'cuda': torch.version.cuda},
            environment=env, determinism=set_determinism())
        pins, historical_sha = load_pins()
        # Historical source/model/package pins stay fixed. Attest this actual environment.
        pins['runtime_gates_open']['gpu_driver'] = driver
        pins['runtime_gates_open']['container_or_env_hash'] = hashlib.sha256(
            '\n'.join(env).encode()).hexdigest()
        report['original_pins_sha256'] = historical_sha
        report['prospective_pins'] = pins
        save()
        processor, report['processor'] = load_processor(str(ROOT / 'data/processor'), pins, require_pin=True)
        standard = Serializer(processor)
        # Separate processor so the video pixel budget cannot mutate NormLens rendering.
        video_processor, _ = load_processor(str(ROOT / 'data/processor'), pins, require_pin=True)
        configure_ego_processor(video_processor)
        video = VideoNormsSerializer(video_processor, visual_range=(512, 512), max_tokens=1280)
        source_ids = json.loads((ROOT / 'data/schedules/source_ids.json').read_text())
        selected = []
        for task, manifest in (
            ('normbank', PROJECT / 'private/prepare_normbank_v1/normbank_examples.jsonl'),
            ('normlens', PROJECT / 'private/prepare_normlens_v1/normlens_examples.jsonl')):
            ids = set(source_ids[task])
            best = None
            for row in rows(manifest):
                if row['example_id'] not in ids:
                    continue
                assert row['split'] == 'train'
                if task == 'normbank':
                    ser = standard.normbank(row['example_id'], row['setting'], row['behavior'], row['constraints'])
                    target = row['label_probs']
                else:
                    path = ROOT / 'data/normlens_images' / row['image']
                    assert sha(path) in row['image_file_sha256s']
                    with Image.open(path) as im:
                        ser = standard.normlens(row['example_id'], row['action'], im.convert('RGB'), text_only=False)
                    target = row['vote_probs']
                candidate = (len(ser.input_ids), row['example_id'], ser, target)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            # Longest training prompt per source; deterministic ties, no test outcomes.
            assert best is not None
            selected.append((task, best))
        accepted = json.loads((ROOT / 'audit/native_input_acceptance.json').read_text())
        longest = max((r for r in accepted['records'] if r['manifest'] == 'full_train.jsonl'
                       and r['condition'] == 'visual_text'), key=lambda r: (r['tokens'], r['id']))
        row = next(r for r in rows(ROOT / 'data/prepared/full_train.jsonl') if r['id'] == longest['id'])
        frames = json.loads((ROOT / 'audit/frame_manifest.json').read_text())
        matching = [f for f in frames if f['clip_path'].endswith('/' + row['video_file'])]
        assert len(matching) == 1
        frame = matching[0]
        path = ROOT / frame['sheet_path']
        assert sha(path) == frame['sheet_sha256']
        with Image.open(path) as im:
            ser = video.videonorms(row, im.convert('RGB'), condition='visual_text')
        selected.append(('videonorms', (len(ser.input_ids), row['id'], ser, row['vote_probs'])))
        model, report['model'] = load_model(args.model_dir, pins)
        model, report['lora'] = apply_lora(model, 17)
        set_train_mode(model)
        native = NativeForward(model, 'cuda')
        params = [p for p in model.parameters() if p.requires_grad]
        for task, (length, key, ser, target) in selected:
            for repeat in range(2):
                model.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
                logits = native(ser, grad=True)
                loss = vote_ce(logits, ser.answer_token_ids, target)
                (loss / 16).backward()
                torch.cuda.synchronize()
                assert torch.isfinite(loss)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                report['measurements'].append({'source': task, 'id': key, 'tokens': length,
                    'repeat': repeat, 'seconds': time.monotonic() - start,
                    'peak_allocated': torch.cuda.max_memory_allocated(),
                    'peak_reserved': torch.cuda.max_memory_reserved(), 'loss': float(loss.detach())})
                save()
        report['status'] = 'passed_forward_backward_only'
        report['remaining_acceptance'] = ['full accumulated optimizer updates', 'checkpoint GPU resume',
            'complete input/runtime sealing', 'paired training and evaluation']
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
