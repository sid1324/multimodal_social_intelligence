"""Bounded, resumable native next-token evaluation on the frozen VideoNorms test.

No inference starts without accepted hardware and a complete final adapter (or
explicit base). Per-example files are atomic; resumed runs require exact identity.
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
from grounded_norm_sft.runtime.ego import configure_ego_processor
from videonorms_runtime import VideoNormsSerializer
from score_videonorms import COHORT, COHORT_SHA, CONDITIONS, score
from h1_inputs import sha


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(tmp, path)


def inputs():
    if sha(COHORT) != COHORT_SHA:
        raise ValueError('Frozen test cohort changed')
    rows = [json.loads(s) for s in COHORT.read_text().splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == 98
    assert all(r['split'] == 'test' for r in rows)
    frames = json.loads((ROOT/'audit/frame_manifest.json').read_text())
    images = {}
    for r in rows:
        matches = [f for f in frames if f['clip_path'].endswith('/'+r['video_file'])]
        if len(matches) != 1:
            raise ValueError('Nonunique frame mapping')
        f = matches[0]
        path = ROOT/f['sheet_path']
        if sha(path) != f['sheet_sha256']:
            raise ValueError('Frame sheet changed')
        images[r['id']] = path
    return rows, images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--profile', required=True, type=Path)
    ap.add_argument('--adapter-run', type=Path)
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
        frame_manifest_sha256=sha(ROOT/'audit/frame_manifest.json'),
        code={name:sha(ROOT/'scripts'/name) for name in
              ('evaluate_videonorms.py','videonorms_runtime.py','score_videonorms.py')},
        arm='base', seed=None, conditions=CONDITIONS)
    run = None
    if args.adapter_run:
        run = json.loads((args.adapter_run/'run.json').read_text())
        if run['status'] != 'complete' or run['mode'] != 'train' or run['next_update'] != 750:
            raise ValueError('Only complete final750 adapters allowed')
        identity.update(arm=run['arm'], seed=run['seed'], checkpoint_sha256=sha(args.adapter_run/'checkpoint.pt'),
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
        ck = torch.load(args.adapter_run/'checkpoint.pt', map_location='cpu', weights_only=True)
        contract = {k:run[k] for k in ('data','code','hardware','profile_sha256','seed','arm')}
        digest = hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
        if ck['input_digest'] != digest or ck['next_update'] != 750:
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
    configure_ego_processor(processor)
    serializer = VideoNormsSerializer(processor,visual_range=(512,512),max_tokens=1280)
    forward = NativeForward(model,'cuda')
    predictions = []
    for r in rows:
        inp = {k:r[k] for k in ('id','input','specific_norm')}
        for condition in CONDITIONS:
            path = args.output/f'{r["id"]}__{condition}.json'
            if path.exists():
                result = json.loads(path.read_text())
                if result['id'] != r['id'] or result['condition'] != condition:
                    raise ValueError('Mismatched resumed prediction')
            else:
                if time.monotonic()-start+120 >= args.max_seconds:
                    write(args.output/'run.json',dict(status='incomplete_time_bound',completed=len(predictions)))
                    return
                t = time.monotonic()
                image = None
                if condition in ('visual_text','frames_norm'):
                    with Image.open(images[r['id']]) as im: image = im.convert('RGB')
                ser = serializer.videonorms(inp,image,condition=condition)
                with torch.no_grad():
                    logits = forward(ser,grad=False)
                    lp = torch.log_softmax(logits[list(ser.answer_token_ids)].float(),dim=-1)
                if not torch.isfinite(lp).all(): raise ValueError('Nonfinite probabilities')
                result = dict(id=r['id'],condition=condition,log_probs=lp.cpu().tolist(),
                              prompt_sha256=ser.prompt_sha256,seconds=time.monotonic()-t)
                write(path,result)
            predictions.append(result)
    result = score(predictions)
    write(args.output/'score.json',result)
    write(args.output/'run.json',dict(status='complete',completed=len(predictions),
          elapsed_seconds=time.monotonic()-start,model=model_receipt,processor=proc_receipt))


if __name__ == '__main__':
    main()
