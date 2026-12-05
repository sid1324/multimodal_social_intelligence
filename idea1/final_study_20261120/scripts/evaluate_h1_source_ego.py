"""Source-only control Ego evaluation on the unchanged prospective H1 sheet cache.

Profiles use the fixed first five IDs only and cannot produce a full400 score.
Per-ID write-once generation artifacts permit safe resumption without selection.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT/'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from grounded_norm_sft.runtime.model import load_model, load_processor, set_determinism
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.ego import (load_ids_manifest, load_inputs, SheetLoader,
    configure_ego_processor, NativeGenerator, run_item, EgoRun)
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.data.egonormia import load_final_data_1853
from grounded_norm_sft.metrics.ego import score_arm
from h1_inputs import sha
from source_eval_contract import validate_source_run
from score_h1 import COHORT_PATH, COHORT_SHA256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--adapter-run', type=Path, required=True)
    ap.add_argument('--cohort', choices=['profile5', 'full400'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-seconds', type=int, required=True)
    args = ap.parse_args()
    if not 600 <= args.max_seconds <= 12*3600:
        raise ValueError('Explicit bounded evaluation required')
    start = time.monotonic()
    profile = json.loads(args.profile.read_text())
    if profile['status'] != 'passed_forward_backward_only':
        raise ValueError('Missing model acceptance')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one accepted CUDA device required')
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).strip()
    hardware = {'name': props.name, 'vram': props.total_memory, 'driver': driver,
                'torch': torch.__version__, 'cuda': torch.version.cuda}
    environment = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    if hardware != profile['hardware'] or environment != profile['environment']:
        raise ValueError('Evaluation device/environment differs from accepted profile')
    pins = profile['prospective_pins']
    ids_doc = load_ids_manifest(COHORT_PATH, COHORT_SHA256)
    source = ROOT.parent/'analysis1_verified/data/egonormia/final_data.json'
    inputs = load_inputs(source, ids_doc)
    ids = ids_doc['ids'] if args.cohort == 'full400' else ids_doc['profiling_ids']
    media_path = ROOT/'audit/ego_media_manifest.json'
    media = json.loads(media_path.read_text())
    assert media['status'] == 'complete' and media['verified'] == 400
    assert [r['id'] for r in media['entries']] == ids_doc['ids']
    sheets = {}
    for row in media['entries']:
        assert row['status'] == 'verified' and row['protocol'] == 'ego_h1_local_decode_v1'
        sheets[row['id']] = dict(row, sheet_path=str(ROOT/row['sheet_path']))
    identity = {'protocol': 'h1_source_ego_local_v1', 'cohort': args.cohort,
                'cohort_sha256': COHORT_SHA256, 'media_sha256': sha(media_path),
                'profile_sha256': sha(args.profile), 'script_sha256': sha(__file__),
                'source_contract_sha256': sha(ROOT/'scripts/source_eval_contract.py')}
    set_determinism()
    model, model_receipt = load_model(args.model_dir, pins)
    arm, seed = 'base', None
    if args.adapter_run:
        run = json.loads((args.adapter_run/'run.json').read_text())
        final_steps = validate_source_run(run, ROOT)
        arm, seed = run['arm'], run['seed']
        model, _ = apply_lora(model, seed)
        checkpoint_path = args.adapter_run/'checkpoint.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        assert checkpoint['next_update'] == final_steps
        contract = {k: run[k] for k in ('data', 'code', 'hardware', 'profile_sha256', 'seed', 'arm')}
        expected = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        if checkpoint['input_digest'] != expected:
            raise ValueError('Adapter checkpoint does not belong to the recorded training run')
        params = {n: p for n,p in model.named_parameters() if p.requires_grad}
        assert set(params) == set(checkpoint['parameters'])
        with torch.no_grad():
            for name, p in params.items():
                value = checkpoint['parameters'][name]
                assert value.dtype == p.dtype == torch.float32 and value.shape == p.shape
                assert torch.isfinite(value).all()
                p.copy_(value)
                assert torch.equal(p.detach().cpu(), value)
        identity['checkpoint_sha256'] = sha(checkpoint_path)
        identity['training_receipt_sha256'] = sha(args.adapter_run/'run.json')
    identity.update(arm=arm, seed=seed)
    model.eval()
    processor, proc_receipt = load_processor(str(ROOT/'data/processor'), pins, require_pin=True)
    configure_ego_processor(processor)
    serializer = Serializer(processor, visual_range=(512,512))
    terminator = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    generator = NativeGenerator(model, processor.tokenizer, terminator, 'cuda')
    loader = SheetLoader()
    def process(key):
        return run_item(inputs[key], loader.load(sheets[key]), serializer, generator,
                        'primary', arm, seed)
    class Budget:
        def allows(self, reserve):
            return time.monotonic()-start+max(120, 2*reserve) < args.max_seconds
    run = EgoRun(args.output, identity, ids, set(), process, (), budget=Budget(), first_item_reserve_s=120)
    run.open()
    result = run.run()
    if result['status'] == 'items_complete':
        run.finalize({'model': model_receipt, 'processor': proc_receipt,
                      'elapsed_seconds': time.monotonic()-start})
        if args.cohort == 'full400':
            raw = [json.loads(s) for s in (args.output/'predictions.jsonl').read_text().splitlines()]
            gold = load_final_data_1853(source, verify_pin=True)['items']
            score = score_arm(gold, raw, ids, arm)
            (args.output/'score.json').write_text(json.dumps(score, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
