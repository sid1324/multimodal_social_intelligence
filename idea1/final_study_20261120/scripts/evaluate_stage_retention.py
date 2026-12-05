"""Bounded, resumable native next-token evaluation on frozen NormBank/NormLens retention cohorts.

Seed43-only reconstructed528 versus original750 diagnostic. Original final-adapter
provenance, replay receipt and accepted hardware are required. Per-example files are atomic; resumed runs require exact identity.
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
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0, str(PROJECT/'src'))
from grounded_norm_sft.runtime.model import prepare_process_env
prepare_process_env()
import torch
from PIL import Image
from grounded_norm_sft.runtime.model import load_model, load_processor, NativeForward, set_determinism
from grounded_norm_sft.runtime.lora import apply_lora
from grounded_norm_sft.serializer import Serializer
from score_retention import MANIFEST as COHORT, MANIFEST_SHA as COHORT_SHA, score
from h1_inputs import sha
from stage_retention_contract import checkpoint_for


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(tmp, path)


def inputs():
    if sha(COHORT) != COHORT_SHA:
        raise ValueError('Frozen retention cohort changed')
    rows = [json.loads(line) for line in COHORT.read_text().splitlines()]
    assert len(rows) == len({(r['task'],r['id']) for r in rows}) == 2291
    images = {}
    for r in rows:
        if r['image']:
            path = ROOT/r['image']['path']
            if sha(path) != r['image']['sha256']:
                raise ValueError('NormLens image changed')
            images[r['id']] = path
    return rows, images


def serialize(serializer, row, images):
    inp = row['input']
    if row['task'] == 'normbank':
        result = serializer.normbank(inp['example_id'],inp['setting'],inp['behavior'],inp['constraints'])
        expected = [35,36,37]
    elif row['task'] == 'normlens':
        with Image.open(images[row['id']]) as im:
            result = serializer.normlens(inp['example_id'],inp['action'],im.convert('RGB'),text_only=False)
        expected = [32,33,34]
    else:
        raise ValueError('Unknown retention task')
    if list(result.answer_token_ids) != expected:
        raise ValueError('Native answer IDs changed')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--profile', required=True, type=Path)
    ap.add_argument('--adapter-run', type=Path, required=True)
    ap.add_argument('--replay-run', type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--max-seconds', required=True, type=int)
    args = ap.parse_args()
    if not 600 <= args.max_seconds <= 21600:
        raise ValueError('Bounded evaluation required')
    deadline = datetime(2026,11,23,0,34,tzinfo=timezone.utc).timestamp()
    remaining = int(deadline-time.time())
    if remaining < 600:
        raise ValueError("Evaluation cutoff reached; preserve report time")
    args.max_seconds = min(args.max_seconds, remaining)
    start = time.monotonic()
    rows, images = inputs()
    profile = json.loads(args.profile.read_text())
    if profile['status'] != 'passed_forward_backward_only' or torch.cuda.device_count() != 1:
        raise ValueError('Accepted single GPU required')
    props = torch.cuda.get_device_properties(0)
    hardware = dict(name=props.name, vram=props.total_memory, torch=torch.__version__, cuda=torch.version.cuda,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())
    env = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    if hardware != profile['hardware'] or env != profile['environment']:
        raise ValueError('Hardware/environment differs from accepted profile')
    identity = dict(cohort_sha256=COHORT_SHA, profile_sha256=sha(args.profile),
        code={name:sha(ROOT/'scripts'/name) for name in
              ('evaluate_stage_retention.py','stage_retention_contract.py','score_retention.py')},
        arm='base', seed=None, tasks=['normbank','normlens'])
    checkpoint_path, expected_update, stage_identity = checkpoint_for(args.adapter_run, args.replay_run)
    identity.update(stage_identity)
    identity['checkpoint_update'] = expected_update
    run = None
    if args.adapter_run:
        run = json.loads((args.adapter_run/'run.json').read_text())
        if run['status'] != 'complete' or run['mode'] != 'train' or run['next_update'] != 750:
            raise ValueError('Only complete final750 adapters allowed')
        identity.update(arm=run['arm'], seed=run['seed'], checkpoint_sha256=sha(checkpoint_path),
                        training_receipt_sha256=sha(args.adapter_run/'run.json'))
    identity = json.loads(json.dumps(identity))
    args.output.mkdir(parents=True, exist_ok=True)
    ident_path = args.output/'identity.json'
    if ident_path.exists():
        if json.loads(ident_path.read_text()) != identity:
            raise ValueError('Resume identity changed')
    elif any(args.output.iterdir()):
        raise ValueError('Nonempty output without identity')
    else:
        write(ident_path, identity)
    set_determinism()
    pins = profile['prospective_pins']
    model, model_receipt = load_model(args.model_dir, pins)
    if run:
        model, _ = apply_lora(model, run['seed'])
        ck = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        contract = {k:run[k] for k in ('data','code','hardware','profile_sha256','seed','arm')}
        digest = hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
        if ck['input_digest'] != digest or ck['next_update'] != expected_update:
            raise ValueError('Checkpoint contract mismatch')
        params = {n:p for n,p in model.named_parameters() if p.requires_grad}
        assert set(params) == set(ck['parameters'])
        with torch.no_grad():
            for name,p in params.items():
                value = ck['parameters'][name]
                assert value.dtype == p.dtype == torch.float32 and value.shape == p.shape
                assert torch.isfinite(value).all()
                p.copy_(value)
                assert torch.equal(p.detach().cpu(), value)
        del ck
    model.eval()
    processor, proc_receipt = load_processor(str(ROOT/'data/processor'),pins,require_pin=True)
    serializer = Serializer(processor)
    forward = NativeForward(model,'cuda')
    predictions = []
    for r in rows:
        path = args.output/f'{r["task"]}__{r["id"]}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['id'] != r['id'] or result['task'] != r['task']:
                raise ValueError('Mismatched resumed retention prediction')
        else:
            if time.monotonic()-start+120 >= args.max_seconds:
                write(args.output/'run.json',dict(status='incomplete_time_bound',completed=len(predictions)))
                return
            t = time.monotonic()
            ser = serialize(serializer,r,images)
            with torch.no_grad():
                logits = forward(ser,grad=False)
                lp = torch.log_softmax(logits.float(),dim=-1)[list(ser.answer_token_ids)]
            if not torch.isfinite(lp).all(): raise ValueError('Nonfinite probabilities')
            result = dict(id=r['id'],task=r['task'],full_logprobs=lp.cpu().tolist(),
                          prompt_sha256=ser.prompt_sha256,seconds=time.monotonic()-t)
            write(path,result)
        predictions.append(result)
    result = score(predictions)
    write(args.output/'score.json',result)
    write(args.output/'run.json',dict(status='complete',completed=len(predictions),
          elapsed_seconds=time.monotonic()-start,model=model_receipt,processor=proc_receipt))


if __name__ == '__main__':
    main()
