"""Disposable real-GPU SRER acceptance on a prospective isolated AWS L40S tier.

No scientific adapter is exported. Original operator and acceptance tolerances apply.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PORT = Path(os.environ.get('SRER_PORT_ROOT', str(ROOT / 'runtime_port'))).resolve()
sys.path.insert(0, str(PORT / 'src'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inventory-log', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--hardware-tier', choices=('aws_l40s_feasibility',), default='aws_l40s_feasibility')
    args = ap.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Refusing to overwrite an acceptance attempt')
    output.mkdir(parents=True)
    report = {'status': 'started', 'scientific_trained_artifact': False,
              'script_sha256': sha(__file__)}

    def save():
        temp = output / 'summary.tmp'
        temp.write_text(json.dumps(report, indent=2) + '\n')
        os.replace(temp, output / 'summary.json')

    save()
    try:
        if PORT == (ROOT / 'runtime_port').resolve():
            raise ValueError('Use a per-job isolated SRER_PORT_ROOT; shared mutable pins are forbidden')
        prepared = json.loads((ROOT / 'audit/runtime_port_preparation.json').read_text())
        actual_sources = {str(p.relative_to(PORT)): sha(p) for p in (PORT / 'src').rglob('*.py')}
        assert actual_sources == prepared['all_source_sha256'], 'deployed port source differs'
        report['source_sha256'] = actual_sources
        from grounded_norm_sft.runtime.model import prepare_process_env
        prepare_process_env()
        import torch
        from grounded_norm_sft.runtime.data_io import ImageLoader
        from grounded_norm_sft.runtime.pins import load_pins, verify_runtime_packages
        from grounded_norm_sft.runtime.model import (check_device, set_determinism,
            load_processor, load_model, receipt_chat_template_text)
        from grounded_norm_sft.runtime.lora import apply_lora
        from grounded_norm_sft.serializer import Serializer
        from grounded_norm_sft.interventions.cache import digest
        from grounded_norm_sft.interventions.eta050 import validate_protocol
        from grounded_norm_sft.interventions.trainer import HybridTrainer
        from grounded_norm_sft.interventions.native_acceptance import run_checks, validate_spec
        from grounded_norm_sft.interventions.pipeline import Budget
        from grounded_norm_sft.schedules import build_training_schedule

        inventory = [json.loads(line) for line in Path(args.inventory_log).read_text().splitlines()
                     if line.startswith('{')]
        assert len(inventory) == 1 and inventory[0]['status'] == 'inventory_and_bf16_backward_passed'
        inventory = inventory[0]
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        props = torch.cuda.get_device_properties(0)
        assert props.name == inventory['gpu'] and props.total_memory == inventory['vram_bytes']
        assert 'L40S' in props.name and props.total_memory >= 44 * 1024**3
        assert inventory.get('hardware_tier') == 'aws_l40s_feasibility'
        assert inventory.get('runtime_and_decoder_verified') is True
        report['hardware_tier'] = args.hardware_tier
        report['training_memory_acceptance'] = 'not established by this fixed-fixture test'
        pins, previous_sha = load_pins()
        # Software/model pins remain unchanged; this amendment attests only hardware/environment.
        verify_runtime_packages(pins)
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                         '--format=csv,noheader'], text=True).strip()
        assert driver == inventory['driver'], 'driver changed after inventory'
        from input_acceptance import verify_decoder
        assert verify_decoder(ROOT / 'audit/input_historical_decoder.json') == inventory['decoder'], 'decoder changed after inventory'
        env = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
        assert hashlib.sha256('\n'.join(env).encode()).hexdigest() == inventory['environment_sha256'], 'package environment changed after inventory'
        pins['srer_port_device'] = {'inventory_passed': True, 'name': props.name,
            'total_memory': props.total_memory, 'capability': list(torch.cuda.get_device_capability(0)),
            'inventory_sha256': sha(args.inventory_log)}
        pins['runtime_gates_open']['gpu_driver'] = driver
        pins['runtime_gates_open']['container_or_env_hash'] = hashlib.sha256('\n'.join(env).encode()).hexdigest()
        pin_path = PORT / 'configs/runtime_pins.json'
        pin_path.write_text(json.dumps(pins, indent=2) + '\n')
        (output / 'runtime_pins.json').write_bytes(pin_path.read_bytes())
        report.update(prior_port_pins_sha256=previous_sha, port_pins_sha256=sha(pin_path),
                      port_pins=pins, hardware=check_device(), environment=env, determinism=set_determinism())
        save()

        recovered = ROOT / 'recovered/multimodal_social_intelligence/grounded_norm_sft'
        existing = ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft'
        oldstudy = ROOT.parent / 'final_study_20261120'
        cfg = json.loads((recovered / 'configs/hybrid_eta050_train_ht_seed17_v1.template.json').read_text())
        staged = json.loads((ROOT / 'audit/staging_manifest.json').read_text())
        amendment = cfg['training_amendment']
        for role in ('diagnostic', 'original_potency', 'user_approval'):
            expected = amendment[role]['sha256']
            matches = [p for p, h in staged['files'].items() if h == expected]
            assert matches, role
            amendment[role]['path'] = str(ROOT / 'recovered' / matches[0])
        dose = validate_protocol(amendment)
        spec = json.loads((recovered / 'configs/hybrid_eta050_family_profile_seed17_200gpuh_v1.template.json').read_text())['profile']['native_acceptance']
        validate_spec(spec)
        key, = spec['fixture_ids']
        bank = spec['normbank_fixture_id']
        processor, report['processor'] = load_processor(str(oldstudy / 'data/processor'), pins, require_pin=True)
        serializer = Serializer(processor)
        streams, targets, image_hash = {}, {}, None
        for task, item_id in [('normlens', key), ('normbank', bank)]:
            manifest = existing / f'private/prepare_{task}_v1/{task}_examples.jsonl'
            assert sha(manifest) == cfg['data'][task + '_manifest_sha256']
            rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
            row, = [r for r in rows if r['example_id'] == item_id]
            assert row['split'] == 'train'
            if task == 'normlens':
                image_path = oldstudy / 'data/normlens_images' / row['image']
                image_hash = sha(image_path)
                assert image_hash in row['image_file_sha256s']
                assert row.get('rgb_sha256'), 'historical decoded-RGB identity required'
                with ImageLoader(oldstudy / 'data/normlens_images').load(row) as image:
                    item = serializer.normlens(item_id, row['action'], image, text_only=False)
                target = row['vote_probs']
            else:
                item = serializer.normbank(item_id, row['setting'], row['behavior'], row['constraints'])
                target = row['label_probs']
            assert len(item.input_ids) <= spec['max_prompt_tokens']
            streams[task] = {item_id: item}
            targets[task] = {item_id: target}
        cache = recovered / 'provenance/psc_train_cache_49723055/runs/hybrid_cache/train_eta050_v1'
        index_path = cache / Path(cfg['train_cache_index']).name
        assert sha(index_path) == cfg['train_cache_index_sha256']
        index = json.loads(index_path.read_text())
        entry = index['entries'][key]['action']
        record = cache / 'records' / Path(entry['path']).name
        assert sha(record) == entry['sha256']
        artifact_pins = dict(model_sha256=digest(pins['model']['safetensors_shard_sha256']),
            processor_sha256=pins['model']['processor_and_chat_template_sha256'],
            template_sha256=hashlib.sha256(receipt_chat_template_text(processor).encode()).hexdigest())
        assert artifact_pins == index['identity']['pins']
        from grounded_norm_sft.interventions.data import fingerprint
        serialized_digest = digest(dict(eager=sorted(fingerprint(item)
            for stream in streams.values() for item in stream.values()), streams=[]))
        oracle_path = ROOT / 'audit/historical_native_fixture.json'
        assert sha(oracle_path) == '4a466003e59dbf0391f33687416449494b1ca81f7b7c4e1e4c7bbe2ae8777dc9'
        oracle = json.loads(oracle_path.read_text())
        expected_digest = oracle['measurements']['trainer_identity']['serialized_inputs_sha256']
        assert serialized_digest == expected_digest, 'historical fixture pixel/input serialization differs'
        report['historical_fixture_serialized_inputs_sha256'] = serialized_digest
        save()
        model, report['model'] = load_model(str(ROOT.parent / 'models/qwen35-9b'), pins)
        model, report['lora'] = apply_lora(model, 17)
        schedule = build_training_schedule([key], [bank], 17, 3, 'H-T')
        trainer = HybridTrainer(model, schedule, streams['normlens'], targets['normlens'],
            streams['normbank'], targets['normbank'], cache_paths={key: record}, pins=artifact_pins,
            image_sha256={key: image_hash}, alignment_ids=index['identity']['alignment_ids'],
            protocol_identity={'srer_hardware_port': 'phase1_v1', 'fixture_spec': spec,
                               'operator_plan_sha256': cfg['operator_plan']['sha256']},
            eta=.5, dose_protocol=dose)
        save()
        report['native_acceptance'] = run_checks(trainer, output=output / 'checks',
            identity={'port_pins_sha256': sha(pin_path), 'fixture_spec': spec,
                      'source_sha256': actual_sources,
                      'script_sha256': sha(__file__)}, budget=Budget(45, 5), fixture_mode=False)
        report['status'] = 'native_checks_completed_review_required_before_training'
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
