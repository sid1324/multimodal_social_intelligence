"""SRER-only matched transfer inference, selected verified native exports only.

Explicit cohort; gold never read. Native serializer/generator unchanged. This
wrapper does not accept H1 checkpoints, select epochs or alter model operators.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
EVAL_CUTOFF = datetime(2026,11,25,16,42,27,tzinfo=timezone.utc).timestamp()
VIDEO_SERIALIZER_SHA256 = '16b4e0edbaef45becd356da75e6b1a8fea9f9ae93bfd6c0922ec79152bf68418'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    os.replace(tmp, path)


from replication_validation import validate_acceptance,validate_export

def main():
    start=time.monotonic()
    ap=argparse.ArgumentParser()
    for name in ('code-root','model-dir','processor-dir','acceptance-summary','adapter-dir','training-run','inputs','output'):
        ap.add_argument('--'+name,required=True,type=Path)
    for name in ('acceptance-sha256','export-sha256','inputs-sha256','original-training-run','cohort-sha256','validator-sha256'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--arm',required=True,choices=['B1','H-T','H-R'])
    ap.add_argument('--dataset',required=True,choices=['videonorms','egonormia'])
    ap.add_argument('--max-seconds',required=True,type=int)
    args=ap.parse_args()
    protocol=json.loads((ROOT/'paired_parallel_v2/evaluation/protocol.json').read_text())
    if protocol['inputs'].get(str(args.inputs.relative_to(WORK)))!=args.inputs_sha256:raise ValueError('Input not in fixed evaluation protocol')
    if sha(Path(__file__).with_name('replication_validation.py'))!=args.validator_sha256:raise ValueError('Validator changed')
    if sha(ROOT/'ego_source_disjoint_v1/cohort.json')!=args.cohort_sha256:raise ValueError('Full cohort changed')
    remaining=min(args.max_seconds,EVAL_CUTOFF-time.time())
    if remaining<300: raise ValueError('No remaining fixed evaluation budget')
    deadline=start+remaining
    sys.path.insert(0,str(args.code_root/'src'))
    from grounded_norm_sft.runtime.model import prepare_process_env
    prepare_process_env()
    pins,acceptance=validate_acceptance(args)
    export,saved,training_identity=validate_export(args,pins)
    if sha(args.inputs)!=args.inputs_sha256: raise ValueError('Frozen input cohort changed')
    rows=[json.loads(line) for line in args.inputs.read_text().splitlines() if line]
    if not rows or len(rows)!=len({r['id'] for r in rows}): raise ValueError('Nonempty unique cohort required')
    plan=json.loads((ROOT/'ego_source_disjoint_v1/batch_plan.json').read_text())
    if args.dataset=='egonormia' and [r['id'] for r in rows] not in [b['ids'] for b in plan['batches']]:raise ValueError('Batch differs from fixed partition')
    if args.dataset=='videonorms' and len(rows)!=542:raise ValueError('Fixed542 VN required')
    forbidden={'label','sensibles','sensible_idx','correct','correct_idx','desc','taxonomy','vote_probs'}
    for row in rows:
        if forbidden & row.keys(): raise ValueError('Gold/description leaked into inference input')
        if sha(WORK/row['sheet_path'])!=row['sheet_sha256']: raise ValueError('Frame sheet changed')
    identity={'dataset':args.dataset,'arm':args.arm,'seed':17,'inputs_sha256':args.inputs_sha256,
              'acceptance_sha256':args.acceptance_sha256,'export_sha256':args.export_sha256,
              'checkpoint_sha256':export['identity']['checkpoint_sha256'],
              'adapter_file_sha256':sha(args.adapter_dir/'adapter_model.safetensors'),
              'code_sha256':sha(__file__),'source_sha256':acceptance['source_sha256'],'full_cohort_sha256':args.cohort_sha256,'validator_sha256':args.validator_sha256}
    tier_fields=('port_pins_sha256','port_source_sha256','native_acceptance_sha256',
                 'input_acceptance_sha256','input_contract_sha256','matched_profile_sha256',
                 'operator_plan_sha256','checkpoint_reduction')
    identity['matched_training']={k:training_identity['protocol'][k] for k in tier_fields}
    identity['matched_training']['adapter_init']=training_identity['adapter_init']
    if any(v is None for v in identity['matched_training'].values()):
        raise ValueError('Incomplete matched training lineage')
    if args.dataset=='videonorms':
        if sha(WORK/'final_study_20261120/scripts/videonorms_runtime.py')!=VIDEO_SERIALIZER_SHA256:
            raise ValueError('Frozen VideoNorms serializer changed')
        identity['videonorms_serializer_sha256']=VIDEO_SERIALIZER_SHA256
    args.output.mkdir(parents=True,exist_ok=True)
    ip=args.output/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity: raise ValueError('Resume identity changed')
    if not ip.exists(): write(ip,identity)
    identity_sha256=sha(ip)
    from grounded_norm_sft.runtime.model import load_model,load_processor,NativeForward,set_determinism
    from grounded_norm_sft.runtime.export import assert_adapter_equal,assert_native_source
    from grounded_norm_sft.runtime.ego import NativeGenerator,configure_ego_processor
    from grounded_norm_sft.serializer import Serializer
    from grounded_norm_sft.prompts import render_ego_sensible
    from peft import PeftModel,get_peft_model_state_dict
    from PIL import Image
    import torch
    set_determinism()
    model,_=load_model(str(args.model_dir),pins)
    # Match the original exporter child: promote adapter slots before copying FP32
    # weights into a BF16 base, then prove bitwise equality to the saved adapter.
    model=PeftModel.from_pretrained(model,str(args.adapter_dir),local_files_only=True,is_trainable=False,autocast_adapter_dtype=True)
    assert_adapter_equal(saved,get_peft_model_state_dict(model))
    if assert_native_source(model)['hooks']: raise ValueError('Inference must have no intervention hooks')
    model.eval()
    processor,_=load_processor(str(args.processor_dir),pins,require_pin=True)
    configure_ego_processor(processor)
    if args.dataset=='videonorms':
        sys.path.insert(0,str(WORK/'final_study_20261120/scripts'))
        from videonorms_runtime import VideoNormsSerializer
        serializer=VideoNormsSerializer(processor,visual_range=(512,512),max_tokens=1280)
        forward=NativeForward(model,'cuda')
    else:
        serializer=Serializer(processor,visual_range=(512,512))
        forward=NativeGenerator(model,processor.tokenizer,processor.tokenizer.convert_tokens_to_ids('<|im_end|>'),'cuda',max_new_tokens=256)
    results=[]
    for row in rows:
        path=args.output/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
        if path.exists():
            result=json.loads(path.read_text())
            if result['id']!=row['id'] or result.get('identity_sha256')!=identity_sha256:
                raise ValueError('Resumed item identity mismatch')
        else:
            if time.monotonic()+180>=deadline:
                write(args.output/'progress.json',{'status':'incomplete_time_bound','completed':len(results),'expected':len(rows)})
                return
            with Image.open(WORK/row['sheet_path']) as im:
                if im.size!=(1024,512): raise ValueError('Expected fixed1024x512 frame sheet')
                image=im.convert('RGB')
            if args.dataset=='videonorms':
                inp={k:row[k] for k in ('id','input','specific_norm')}
                ser=serializer.videonorms(inp,image,condition='visual_text')
                expected=row['native_reference']
                actual={'prompt_sha256':ser.prompt_sha256,'tokens':len(ser.input_ids),
                        'visual_tokens':ser.num_visual_tokens,'answer_token_ids':ser.answer_token_ids}
                if actual!=expected: raise ValueError('Native VideoNorms serialization differs from fixed CPU reference')
                with torch.no_grad():
                    logits=forward(ser,grad=False)
                    lp=torch.log_softmax(logits[list(ser.answer_token_ids)].float(),dim=-1)
                    log_answer_mass=(torch.logsumexp(logits[list(ser.answer_token_ids)].float(),dim=-1)
                                     -torch.logsumexp(logits.float(),dim=-1))
                if not torch.isfinite(lp).all(): raise ValueError('Nonfinite log probabilities')
                if not torch.isfinite(log_answer_mass) or float(log_answer_mass)>1e-6:
                    raise ValueError('Invalid native G/H probability mass')
                result={'id':row['id'],'log_probs':lp.cpu().tolist(),
                        'log_answer_mass':float(log_answer_mass), 'prompt_sha256':ser.prompt_sha256}
            else:
                user_text=render_ego_sensible(row['behaviors'])
                if hashlib.sha256(user_text.encode()).hexdigest()!=row['sensible_user_text_sha256']:
                    raise ValueError('Original sensible prompt text differs from cohort receipt')
                ser=serializer.ego('ego_sensible',row['id'],user_text,image,text_only=False)
                result={'id':row['id'],'generation':forward(ser),'prompt_sha256':ser.prompt_sha256}
            result['identity_sha256']=identity_sha256
            write(path,result)
        results.append(result)
    predictions=args.output/'predictions.jsonl'
    content=''.join(json.dumps(r,sort_keys=True)+'\n' for r in results)
    if predictions.exists() and predictions.read_text()!=content: raise ValueError('Final predictions conflict')
    predictions.write_text(content)
    write(args.output/'progress.json',{'status':'complete','completed':len(results),'expected':len(rows),'predictions_sha256':sha(predictions)})


if __name__=='__main__':
    main()
