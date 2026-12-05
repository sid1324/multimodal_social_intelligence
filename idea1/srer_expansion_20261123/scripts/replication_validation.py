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
EVAL_CUTOFF = datetime(2026,11,24,18,40,1,tzinfo=timezone.utc).timestamp()
VIDEO_SERIALIZER_SHA256 = '16b4e0edbaef45becd356da75e6b1a8fea9f9ae93bfd6c0922ec79152bf68418'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    os.replace(tmp, path)


def validate_acceptance(args):
    if sha(args.acceptance_summary) != args.acceptance_sha256:
        raise ValueError('Acceptance summary changed')
    summary = json.loads(args.acceptance_summary.read_text())
    if summary['status'] != 'native_checks_completed_review_required_before_training':
        raise ValueError('Completed real native acceptance required')
    if not summary.get('source_sha256'):
        raise ValueError('Acceptance has no full scientific source binding')
    actual_source={str(p.relative_to(args.code_root)):sha(p) for p in (args.code_root/'src').rglob('*.py')}
    if actual_source != summary['source_sha256']:
        raise ValueError('Accepted full scientific source tree changed')
    receipt_path = Path(summary['native_acceptance']['path'])
    if sha(receipt_path) != summary['native_acceptance']['sha256']:
        raise ValueError('Native acceptance receipt changed')
    native = json.loads(receipt_path.read_text())
    if native['fixture_mode'] or native['evidence_kind'] != 'real_9b_native_training_acceptance':
        raise ValueError('Fixture-only acceptance cannot authorize inference')
    if native.get('source_sha256')!=summary['source_sha256'] or native.get('port_pins_sha256')!=summary['port_pins_sha256']:
        raise ValueError('Native checks are not bound to the summary source/runtime')
    expected_checks = {'native_inventory_alignment','source_algebra','prefix_isolation','endpoint_gradients',
                       'checkpointing_sequential_equivalence','same_environment_resume','native_disabled_repeats','bf16_native_reference'}
    if set(native['checks']) != expected_checks:
        raise ValueError('Incomplete native acceptance')
    for check in native['checks'].values():
        if check['exit_code'] != 0 or sha(check['evidence']['path']) != check['evidence']['sha256']:
            raise ValueError('Native acceptance check failed/changed')
    pin_path = args.acceptance_summary.parent/'runtime_pins.json'
    if sha(pin_path) != summary['port_pins_sha256']:
        raise ValueError('Acceptance runtime pins changed')
    pins = json.loads(pin_path.read_text())
    if pins != summary['port_pins']:
        raise ValueError('Acceptance embedded pins differ')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one GPU required')
    p = torch.cuda.get_device_properties(0)
    hardware = {'name':p.name,'total_memory':p.total_memory,'capability':list(torch.cuda.get_device_capability(0)),
                'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version()}
    if any(summary['hardware'].get(k) != v for k,v in hardware.items()):
        raise ValueError('Inference GPU/runtime differs from accepted tier')
    driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    if driver != pins['runtime_gates_open']['gpu_driver']:
        raise ValueError('Inference driver differs from acceptance')
    environment = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    if environment != summary['environment'] or hashlib.sha256('\n'.join(environment).encode()).hexdigest() != pins['runtime_gates_open']['container_or_env_hash']:
        raise ValueError('Inference package environment differs from acceptance')
    return pins, summary



def relocated_checkpoint(path, args):
    original = Path(args.original_training_run)
    relative = Path(path).relative_to(original)
    if relative.parts[:1] != ('checkpoints',) or '..' in relative.parts:
        raise ValueError('Unexpected archived checkpoint path')
    return args.training_run / relative

def validate_export(args, pins):
    from grounded_norm_sft.io_utils import read_json
    from grounded_norm_sft.interventions.cache import digest
    from grounded_norm_sft.runtime.checkpoint import verify_checkpoint_dir
    from grounded_norm_sft.runtime.train import select_epoch
    from grounded_norm_sft.runtime.tensorio import load_tensors
    from grounded_norm_sft.runtime.export import assert_adapter_equal, export_tolerance
    from grounded_norm_sft.runtime.lora import adapter_sha256, target_regex
    from grounded_norm_sft.runtime.pins import processor_assets_digest
    from grounded_norm_sft.constants import LORA_RANK,LORA_ALPHA,LORA_DROPOUT
    report_path = args.adapter_dir/'export_report.json'
    if sha(report_path) != args.export_sha256:
        raise ValueError('Export report changed')
    report = json.loads(report_path.read_text())
    identity = report['identity']
    if report.get('passed') is not True or identity.get('arm') != args.arm or str(identity.get('seed')) != '17':
        raise ValueError('Wrong or unverified export')
    if report['processor_assets'] != {'fixture_only':False,'sha256':pins['model']['processor_and_chat_template_sha256']}:
        raise ValueError('Wrong export processor identity')
    if processor_assets_digest(args.adapter_dir)[0] != pins['model']['processor_and_chat_template_sha256']:
        raise ValueError('Export processor changed')
    if identity.get('model') != digest(pins['model']['safetensors_shard_sha256']):
        raise ValueError('Export base model differs from pinned model')
    config = json.loads((args.adapter_dir/'adapter_config.json').read_text())
    required = dict(peft_type='LORA',r=LORA_RANK,lora_alpha=LORA_ALPHA,lora_dropout=LORA_DROPOUT,bias='none',target_modules=target_regex())
    if any(config.get(k)!=v for k,v in required.items()) or any(config.get(k) for k in ('rank_pattern','alpha_pattern','use_dora','use_rslora','modules_to_save','lora_bias')):
        raise ValueError('Unexpected LoRA configuration')
    if report['tolerance'] != export_tolerance(report['native_repeat_floor']) or not report['fixtures']:
        raise ValueError('Invalid export tolerance/fixtures')
    reloads = report['reloads']
    if len(reloads)!=2 or len({r['pid'] for r in reloads})!=2 or any(r.get('passed') is not True or r.get('project_imports') != [] or r.get('delta_backend')!='torch_native_fallback' or r.get('adapter',{}).get('bitwise_equal') is not True or not math.isfinite(r['max_abs_logprob_diff']) or r['max_abs_logprob_diff']>report['tolerance'] for r in reloads):
        raise ValueError('Two independent clean reload proofs required')
    if report['lifecycle'].get('exclusive_gpu') is not True or report['lifecycle']['source_devices_before_children'] != ['cpu']:
        raise ValueError('Wrong native export lifecycle')
    selection = read_json(args.training_run/'selection.json',verify=True)
    run_identity = read_json(args.training_run/'identity.json',verify=True)
    if selection['identity'] != run_identity or digest(run_identity)!=identity['run_identity_sha256'] or sha(args.training_run/'selection.json')!=identity['selection_sha256']:
        raise ValueError('Export not bound to selected training identity')
    if run_identity['arm'] != args.arm or (args.arm!='B1' and run_identity['eta']!=.5):
        raise ValueError('Wrong training arm/dose')
    schedule=read_json(args.training_run/'schedule.json',verify=True)
    if digest(schedule)!=run_identity['schedule_sha256'] or schedule['run_seed']!=17 or schedule['epochs']!=3:
        raise ValueError('Training schedule/seed differs from bound original schedule')
    epochs=[read_json(args.training_run/'dev_results'/f'epoch{e}.json',verify=True) for e in range(3)]
    expected=select_epoch(epochs,3)
    expected['checkpoint']=next(r['checkpoint'] for r in epochs if r['epoch']==expected['selected_epoch'])
    if selection != dict(expected,identity=run_identity):
        raise ValueError('Selected epoch does not follow original development rule')
    for row in epochs:
        ck=relocated_checkpoint(row['checkpoint']['dir'],args)
        verify_checkpoint_dir(ck,args.training_run)
        state=read_json(ck/'state.json',verify=True)
        if sha(ck/'MANIFEST.json')!=row['checkpoint']['manifest_sha256'] or state['identity']!=run_identity or state['kind']!='epoch' or state['epoch']!=row['epoch'] or state['total_updates']!=261 or state['next_update']!=row['checkpoint']['next_update'] or (row['epoch']==2 and state['next_update']!=261):
            raise ValueError('Incomplete or changed original261-update horizon')
    chosen=relocated_checkpoint(selection['checkpoint']['dir'],args)
    selected,_=load_tensors(chosen/'adapter.safetensors')
    if sha(chosen/'MANIFEST.json')!=identity['checkpoint_sha256'] or adapter_sha256(selected)!=identity['adapter_sha256']:
        raise ValueError('Selected checkpoint differs from export')
    saved,_=load_tensors(args.adapter_dir/'adapter_model.safetensors')
    assert_adapter_equal({k.replace('.default.','.'):v for k,v in selected.items()},saved)
    return report,saved,run_identity


def main():
    start=time.monotonic()
    ap=argparse.ArgumentParser()
    for name in ('code-root','model-dir','processor-dir','acceptance-summary','adapter-dir','training-run','inputs','output'):
        ap.add_argument('--'+name,required=True,type=Path)
    for name in ('acceptance-sha256','export-sha256','inputs-sha256'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--arm',required=True,choices=['B1','H-T','H-R'])
    ap.add_argument('--dataset',required=True,choices=['videonorms','egonormia'])
    ap.add_argument('--max-seconds',required=True,type=int)
    args=ap.parse_args()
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
    forbidden={'label','sensibles','sensible_idx','correct','correct_idx','desc','taxonomy','vote_probs'}
    for row in rows:
        if forbidden & row.keys(): raise ValueError('Gold/description leaked into inference input')
        if sha(WORK/row['sheet_path'])!=row['sheet_sha256']: raise ValueError('Frame sheet changed')
    identity={'dataset':args.dataset,'arm':args.arm,'seed':17,'inputs_sha256':args.inputs_sha256,
              'acceptance_sha256':args.acceptance_sha256,'export_sha256':args.export_sha256,
              'checkpoint_sha256':export['identity']['checkpoint_sha256'],
              'adapter_file_sha256':sha(args.adapter_dir/'adapter_model.safetensors'),
              'code_sha256':sha(__file__),'source_sha256':acceptance['source_sha256']}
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
