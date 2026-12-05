"""Fixed32 Ego diagnostics paired to a completed prospective H1 primary run.

Diagnostics use the original frozen32 IDs and cannot replace primary accuracy.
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
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT/'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from grounded_norm_sft.runtime.model import load_model, load_processor, set_determinism
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.runtime.ego import (load_ids_manifest, load_inputs, SheetLoader,
    configure_ego_processor, NativeGenerator, run_item, EgoRun, candidate_scores)
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.data.egonormia import load_final_data_1853
from grounded_norm_sft.metrics.ego import score_arm, rotation_report, candidate_report
from collect_h1_results import verified_json
from h1_inputs import sha
from score_h1 import COHORT_PATH, COHORT_SHA256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--adapter-run', type=Path)
    ap.add_argument('--primary-run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-seconds', type=int, required=True)
    args = ap.parse_args()
    if not 600 <= args.max_seconds <= 12*3600:
        raise ValueError('Explicit bounded evaluation required')
    remaining = int(datetime(2026,11,23,0,34,tzinfo=timezone.utc).timestamp()-time.time())
    if remaining < 600: raise ValueError("Evaluation cutoff reached")
    args.max_seconds = min(args.max_seconds, remaining)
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
    ids = ids_doc['diagnostic_ids']
    primary = verified_json(args.primary_run/'manifest.json')
    if primary['complete'] is not True or primary['cohort_ids'] != ids_doc['ids'] or primary['predicted'] != 400 or primary['failed'] or primary['decode_failed']:
        raise ValueError('Complete unchanged primary400 required')
    if sha(args.primary_run/'predictions.jsonl') != primary['predictions_sha256']:
        raise ValueError('Primary predictions changed')
    pi = primary['identity']
    if pi['cohort'] != 'full400' or pi['cohort_sha256'] != COHORT_SHA256 or pi['protocol'] != 'h1_ego_local_v1':
        raise ValueError('Wrong primary experiment')
    if pi['profile_sha256'] != sha(args.profile) or pi['script_sha256'] != sha(ROOT/'scripts/evaluate_h1_ego.py'):
        raise ValueError('Primary runtime or evaluator mismatch')
    if pi.get('arm') != ('base' if args.adapter_run is None else json.loads((args.adapter_run/'run.json').read_text())['arm']):
        raise ValueError('Primary arm mismatch')
    media_path = ROOT/'audit/ego_media_manifest.json'
    media = json.loads(media_path.read_text())
    assert media['status'] == 'complete' and media['verified'] == 400
    assert [r['id'] for r in media['entries']] == ids_doc['ids']
    sheets = {}
    for row in media['entries']:
        assert row['status'] == 'verified' and row['protocol'] == 'ego_h1_local_decode_v1'
        sheets[row['id']] = dict(row, sheet_path=str(ROOT/row['sheet_path']))
    identity = {'protocol': 'h1_ego_diag32_v1', 'cohort': 'diag32',
                'primary_manifest_sha256': sha(args.primary_run/'manifest.json'),
                'cohort_sha256': COHORT_SHA256, 'media_sha256': sha(media_path),
                'profile_sha256': sha(args.profile), 'script_sha256': sha(__file__)}
    set_determinism()
    model, model_receipt = load_model(args.model_dir, pins)
    arm, seed = 'base', None
    if args.adapter_run:
        run = json.loads((args.adapter_run/'run.json').read_text())
        if run['mode'] != 'train' or run['status'] != 'complete' or run['next_update'] != 750:
            raise ValueError('Only the complete prespecified final checkpoint is evaluable')
        arm, seed = run['arm'], run['seed']
        model, _ = apply_lora(model, seed)
        checkpoint_path = args.adapter_run/'checkpoint.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        assert checkpoint['next_update'] == 750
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
    for key in ("arm","seed","media_sha256","profile_sha256","checkpoint_sha256","training_receipt_sha256"):
        if identity.get(key) != pi.get(key): raise ValueError(f"Diagnostic pairing mismatch: {key}")
    model.eval()
    processor, proc_receipt = load_processor(str(ROOT/'data/processor'), pins, require_pin=True)
    configure_ego_processor(processor)
    serializer = Serializer(processor, visual_range=(512,512))
    terminator = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    generator = NativeGenerator(model, processor.tokenizer, terminator, 'cuda')
    loader = SheetLoader()
    def process(key):
        return run_item(inputs[key], loader.load(sheets[key]), serializer, generator,
                        'diag', arm, seed, candidates=lambda ser: candidate_scores(model, processor.tokenizer, ser, terminator, 'cuda'))
    class Budget:
        def allows(self, reserve):
            return time.monotonic()-start+max(120, 2*reserve) < args.max_seconds
    run = EgoRun(args.output, identity, ids, set(), process, (), budget=Budget(), first_item_reserve_s=120)
    run.open()
    result = run.run()
    if result['status'] == 'items_complete':
        run.finalize({'model': model_receipt, 'processor': proc_receipt,
                      'elapsed_seconds': time.monotonic()-start})
        raw = [json.loads(line) for line in (args.output/'predictions.jsonl').read_text().splitlines()]
        original = {r['id']:r for r in [json.loads(line) for line in (args.primary_run/'predictions.jsonl').read_text().splitlines()]}
        gold = load_final_data_1853(source, verify_pin=True)['items']
        primary_score = score_arm(gold,[original[i] for i in ids],ids,arm)
        native_iou = {r['id']:r['iou'] for r in primary_score['per_item']}
        rotations = {r:{row['id']:row['rotations'][str(r)]['raw'] for row in raw} for r in (1,2,3,4)}
        score = {'rotations':rotation_report(gold,{i:original[i]['sensible']['raw'] for i in ids},rotations,ids),
                 'candidates':candidate_report(gold,{r['id']:r['candidates']['logprobs'] for r in raw},native_iou,ids)}
        (args.output/'score.json').write_text(json.dumps(score,indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
