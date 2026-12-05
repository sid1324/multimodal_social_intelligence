"""CPU-only historical input/decoder acceptance for the faithful SRER port.

Validates all NormLens train/dev action and generic supports and the exact seed17
NormBank draw cohort. No model loading, GPU execution, mask recomputation or labels
from transfer benchmarks. The receipt is an input gate, not native GPU acceptance.
"""
import argparse
import ast
import base64
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_RECEIPT_SHA = '4a466003e59dbf0391f33687416449494b1ca81f7b7c4e1e4c7bbe2ae8777dc9'
FIXTURE_INPUT_SHA = '8c253f93f3b9bb85e29768063a4b8039dc25314a3975b73f789f09e9464486b4'
DECODER_RECEIPT_SHA = 'c7a21536350b7a78376b5baa7f83dfa55cdb215bc5b6b12f872eaea1ec1f0711'
GENERATED = {'INSTALLER', 'REQUESTED', 'direct_url.json', 'RECORD', 'RECORD.jws', 'RECORD.p7s'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def decoder_package_identity(dist):
    """Reconstruct the old verifier's aggregate from actual installed file bytes.

    Generated installer metadata, pyc and console wrappers were excluded by the
    historical verifier. Every remaining file is counted and hashed, not trusted
    solely from its installed RECORD entry.
    """
    require(dist.files is not None, 'decoder distribution lacks file inventory')
    package_hashes, paths = {}, {}
    for entry in dist.files:
        relative = str(entry)
        parts = Path(relative).parts
        if '__pycache__' in parts or relative.endswith('.pyc') or parts[0] == '..':
            continue
        if len(parts) == 2 and parts[0].endswith('.dist-info') and parts[1] in GENERATED:
            continue
        path = Path(dist.locate_file(entry))
        require(path.is_file() and not path.is_symlink(), 'missing/nonregular decoder file: ' + relative)
        value = sha(path)
        package_hashes[relative] = 'sha256=' + base64.urlsafe_b64encode(bytes.fromhex(value)).decode().rstrip('=')
        paths[relative] = value
    return {'file_hashes_sha256': canonical_digest(package_hashes), 'verified_files': len(paths),
            'paths': paths}


def verify_decoder(receipt_path):
    require(sha(receipt_path) == DECODER_RECEIPT_SHA, 'historical decoder receipt hash mismatch')
    historical = json.loads(Path(receipt_path).read_text())
    require(historical['status'] == 'verified', 'historical decoder evidence not verified')
    require(platform.python_implementation() == historical['python']['implementation'], 'Python implementation differs')
    require(platform.python_version() == historical['python']['version'], 'Python version differs from historical decoder')
    require(sys.platform == 'linux' and platform.machine() == 'x86_64', 'historical Linux x86_64 decoder tier required')
    result = {}
    for wheel in historical['wheels']:
        # This gate covers NormLens still-image training and NormBank text only.
        # PyAV is not executed here; video decode belongs to the evaluation gate.
        if wheel['import_facts']['module'] != 'PIL':
            continue
        old = wheel['installed']
        dist = importlib.metadata.distribution(old['distribution_name'])
        require(dist.version == old['distribution_version'], 'decoder distribution version differs')
        current = decoder_package_identity(dist)
        require(current['verified_files'] == old['verified_files'], 'decoder file count differs')
        require(current['file_hashes_sha256'] == old['file_hashes_sha256'], 'decoder package bytes differ')
        for binary in old['native_binaries']:
            require(current['paths'].get(binary['path']) == binary['sha256'], 'decoder native library differs')
        facts = wheel['import_facts']
        module = importlib.import_module(facts['module'])
        expected_module = Path(dist.locate_file(facts['module'] + '/__init__.py')).resolve()
        require(Path(module.__file__).resolve() == expected_module, 'imported decoder comes from another installation')
        require(module.__version__ == facts['__version__'], 'imported decoder version differs')
        if facts['module'] == 'PIL':
            features = importlib.import_module('PIL.features')
            require(features.version('libjpeg_turbo') == facts['libjpeg_turbo'], 'libjpeg turbo differs')
        result[old['distribution_name']] = {'version': dist.version,
            'file_hashes_sha256': current['file_hashes_sha256'], 'verified_files': current['verified_files'],
            'native_binary_count': len(old['native_binaries'])}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port-root', type=Path, default=ROOT / 'runtime_port')
    ap.add_argument('--project-root', type=Path, default=ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft')
    ap.add_argument('--recovered-root', type=Path, default=ROOT / 'recovered/multimodal_social_intelligence/grounded_norm_sft')
    ap.add_argument('--processor-dir', type=Path, default=ROOT.parent / 'final_study_20261120/data/processor')
    ap.add_argument('--image-dir', type=Path, default=ROOT.parent / 'final_study_20261120/data/normlens_images')
    ap.add_argument('--decoder-receipt', type=Path, default=ROOT / 'audit/input_historical_decoder.json')
    ap.add_argument('--fixture-receipt', type=Path, default=ROOT / 'audit/input_historical_fixture.json')
    ap.add_argument('--source-receipt', type=Path, default=ROOT / 'audit/runtime_port_preparation.json')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), 'refusing to overwrite input acceptance attempt')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'srer_input_acceptance_v1', 'status': 'started',
              'script_sha256': sha(__file__), 'gpu_acceptance': False, 'scientific_training': False,
              'scope': 'all1395 NormLens train and296 dev inputs; both support kinds; exact seed17 NormBank draws'}
    started = time.monotonic()

    def save():
        report['elapsed_seconds'] = time.monotonic() - started
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        os.replace(temp, args.output)

    save()
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        sys.path.insert(0, str(args.port_root / 'src'))
        source = json.loads(args.source_receipt.read_text())
        for relative, expected in source['unchanged_source_sha256'].items():
            require(sha(args.port_root / relative) == expected, 'scientific source changed: ' + relative)
        def non_device_model_ast(path):
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body
                         if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'check_device')]
            return ast.dump(tree, include_attributes=False)
        model_relative = 'src/grounded_norm_sft/runtime/model.py'
        require(non_device_model_ast(args.port_root / model_relative) ==
                non_device_model_ast(args.recovered_root / model_relative),
                'runtime/model.py changed outside the separately reviewed device gate')
        report['scientific_source_receipt_sha256'] = sha(args.source_receipt)
        report['runtime_model_source_sha256'] = sha(args.port_root / 'src/grounded_norm_sft/runtime/model.py')
        report['decoder'] = verify_decoder(args.decoder_receipt)
        report['historical_decoder_receipt_sha256'] = sha(args.decoder_receipt)
        from grounded_norm_sft.runtime.model import prepare_process_env, load_processor, receipt_chat_template_text
        prepare_process_env()
        from grounded_norm_sft.runtime.pins import load_pins
        from grounded_norm_sft.serializer import Serializer
        from grounded_norm_sft.interventions.data import ManifestInputs, fingerprint
        from grounded_norm_sft.interventions.cache import digest, provenance, read_record
        from grounded_norm_sft.schedules import build_training_schedule
        import torch
        torch.set_num_threads(4)
        pins, pins_sha = load_pins(args.port_root / 'configs/runtime_pins.json')
        processor, processor_receipt = load_processor(str(args.processor_dir), pins, require_pin=True)
        serializer = Serializer(processor)
        report.update(runtime_pins_sha256=pins_sha, processor_receipt=processor_receipt)
        artifact_pins = dict(model_sha256=digest(pins['model']['safetensors_shard_sha256']),
            processor_sha256=pins['model']['processor_and_chat_template_sha256'],
            template_sha256=hashlib.sha256(receipt_chat_template_text(processor).encode()).hexdigest())
        alignment = dict(image_token_id=serializer.image_token_id, vision_start_id=serializer.vision_start_id,
                         vision_end_id=serializer.vision_end_id, merge_size=serializer.merge_size)
        cfg = json.loads((args.recovered_root / 'configs/hybrid_eta050_train_ht_seed17_v1.template.json').read_text())
        paths = {task: args.project_root / f'private/prepare_{task}_v1/{task}_examples.jsonl'
                 for task in ('normlens', 'normbank')}
        report['manifest_sha256'] = {task: sha(path) for task, path in paths.items()}
        for task in paths:
            require(report['manifest_sha256'][task] == cfg['data'][task + '_manifest_sha256'], 'manifest drift: ' + task)
        nl = {split: ManifestInputs(paths['normlens'], report['manifest_sha256']['normlens'], serializer,
                 task='normlens', split=split, pins=artifact_pins, image_dir=args.image_dir)
              for split in ('train', 'dev')}
        nb = ManifestInputs(paths['normbank'], report['manifest_sha256']['normbank'], serializer,
                            task='normbank', split='train', pins=artifact_pins)
        require(len(nl['train']) == 1395 and len(nl['dev']) == 296, 'original NormLens cohort size differs')
        require(sha(args.fixture_receipt) == FIXTURE_RECEIPT_SHA, 'historical fixture receipt mismatch')
        fixture = json.loads(args.fixture_receipt.read_text())['measurements']
        key, = fixture['fixture_ids']
        bank, = fixture['normbank_ids']
        actual = digest(dict(eager=sorted([fingerprint(nl['train'][key]), fingerprint(nb[bank])]), streams=[]))
        require(fixture['trainer_identity']['serialized_inputs_sha256'] == FIXTURE_INPUT_SHA, 'historical input oracle differs')
        require(actual == FIXTURE_INPUT_SHA, 'historical fixture pixel/token serialization differs')
        report['historical_fixture'] = {'receipt_sha256': sha(args.fixture_receipt), 'serialized_inputs_sha256': actual,
                                        'exact_pixel_tensor_and_token_parity': True}
        report['splits'] = {}
        for split, inputs in nl.items():
            relative = ('provenance/psc_train_cache_49723055/runs/hybrid_cache/train_eta050_v1' if split == 'train'
                        else 'provenance/psc_hybrid_cache_49701255/runs/hybrid_cache/dev_v1')
            cache = args.recovered_root / relative
            config_key = 'train_cache_index' if split == 'train' else 'dev_cache_index'
            index_path = cache / Path(cfg[config_key]).name
            require(sha(index_path) == cfg[config_key + '_sha256'], 'historical cache index mismatch')
            index = json.loads(index_path.read_text())
            require(index.get('complete') is True and set(index['entries']) == set(inputs), 'cache coverage differs')
            expected_source = dict(index['identity']['source'])
            expected_source.pop('launch_provenance', None)
            require(expected_source == inputs.identity, 'manifest/source/serializer policy differs')
            require(index['identity']['pins'] == artifact_pins and index['identity']['alignment_ids'] == alignment,
                    'cache model/processor/alignment pins differ')
            fingerprints, supported, tokens = {}, 0, []
            for ordinal, key in enumerate(inputs, 1):
                item = inputs[key]  # Original loader verifies decoded RGB against the historical manifest.
                fingerprints[key] = fingerprint(item)
                tokens.append((len(item.input_ids), key))
                entries = index['entries'][key]
                require(set(entries) == {'action', 'generic'}, 'cache kinds differ')
                image = inputs._loader.load(inputs._rows[key])
                try:
                    generic = serializer.selector_generic(inputs._rows[key]['rgb_sha256'], image)
                finally:
                    image.close()
                for field in ('pixel_values', 'image_grid_thw'):
                    require(torch.equal(torch.as_tensor(item.model_inputs[field]), torch.as_tensor(generic.model_inputs[field])),
                            'action/generic processed pixels differ')
                for kind, serialized in [('action', item), ('generic', generic)]:
                    entry = entries[kind]
                    path = cache / 'records' / Path(entry['path']).name
                    diagnostic = cache / 'records' / Path(entry['diagnostics_path']).name
                    require(sha(path) == entry['sha256'] and sha(diagnostic) == entry['diagnostics_sha256'], 'cache bytes differ')
                    record = read_record(path, expected_provenance=provenance(serialized,
                        **dict(artifact_pins, image_sha256=inputs.image_sha256[key]), **alignment))
                    require(record['sha256'] == entry['record_sha256'], 'internal record checksum differs')
                    if kind == 'action':
                        supported += bool(record['payload']['support']['supported'])
                if ordinal % 100 == 0:
                    report['progress'] = {'split': split, 'validated': ordinal, 'total': len(inputs)}
                    save()
            report['splits'][split] = {'items': len(inputs), 'supported': supported,
                'cache_records_verified': len(inputs) * 2, 'cache_index_sha256': sha(index_path),
                'source_identity': inputs.identity, 'serialized_fingerprints_sha256': digest(fingerprints),
                'longest_prompt': {'tokens': max(tokens)[0], 'id': max(tokens)[1]}}
            save()
        schedules = {arm: build_training_schedule(list(nl['train']), list(nb), 17, 3, arm)
                     for arm in ('B1', 'H-T', 'H-R')}
        for arm, schedule in schedules.items():
            require(schedule['total_updates'] == 261 and schedule['total_microbatches'] == 4185, 'production schedule differs')
            require([(r['normlens_id'], r['normbank_id'], r['update']) for r in schedule['rows']] ==
                    [(r['normlens_id'], r['normbank_id'], r['update']) for r in schedules['B1']['rows']], 'arm exposure mismatch')
        bank_ids = sorted({row['normbank_id'] for row in schedules['B1']['rows']})
        bank_fingerprints, bank_lengths = {}, []
        for key in bank_ids:
            item = nb[key]
            bank_fingerprints[key] = fingerprint(item)
            bank_lengths.append((len(item.input_ids), key))
        report['normbank'] = {'manifest_train_items': len(nb), 'scheduled_unique_items': len(bank_ids),
            'scheduled_fingerprints_sha256': digest(bank_fingerprints),
            'longest_prompt': {'tokens': max(bank_lengths)[0], 'id': max(bank_lengths)[1]},
            'scope': 'all actually scheduled seed17 draws; no NormBank dev selection'}
        report['schedule_sha256'] = {arm: digest(schedule) for arm, schedule in schedules.items()}
        report['artifact_pins'] = artifact_pins
        report['scientific_input_identity'] = {
            'artifact_pins': artifact_pins,
            'manifest_sha256': report['manifest_sha256'],
            'unchanged_source_sha256': source['unchanged_source_sha256'],
            'non_device_model_ast_sha256': hashlib.sha256(non_device_model_ast(args.port_root / model_relative).encode()).hexdigest(),
            'decoder': report['decoder'],
            'historical_fixture': report['historical_fixture'],
            'splits': report['splits'], 'normbank': report['normbank'],
            'schedule_sha256': report['schedule_sha256']}
        report['input_contract_sha256'] = digest(report['scientific_input_identity'])
        report['runtime_pins_hash_role'] = 'Recorded execution context only; hardware changes require separate native acceptance but do not change this scientific input identity.'
        report['status'] = 'passed'
        report['limitations'] = ['No full historical processed-tensor oracle exists here beyond the fixed fixture.',
            'Full-cohort equivalence is supported by decoded-RGB hashes, identical decoder/processor/source bytes, serializer policy and cache provenance.',
            'This receipt does not establish GPU memory, operator numerics, training completion or efficacy.']
        report.pop('progress', None)
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
