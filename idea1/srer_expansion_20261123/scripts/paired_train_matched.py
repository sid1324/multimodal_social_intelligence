"""Matched SRER port runner using the original training and selection machinery.

Admission is deliberately separate from historical PSC envelopes. Run --check
first. No executable launch is populated until real acceptance/input/profile
artifacts are supplied; this script never turns a fixture result into authority.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from paired_train_contract import artifact, digest, sha, validate

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def build_cache(index_spec, inputs, artifact_pins, alignment):
    """Recheck every serialized input against the immutable frozen support cache.

    The new input-acceptance receipt explicitly covers acquisition/port source
    compatibility. This routine does not forge the producer's source identity.
    """
    from grounded_norm_sft.interventions.cache import provenance, read_record
    index_path, index = artifact(index_spec, ROOT)
    if not index.get('complete') or set(index['entries']) != set(inputs):
        raise ValueError('Incomplete cache population')
    if index['identity']['pins'] != artifact_pins or index['identity']['alignment_ids'] != alignment:
        raise ValueError('Cache model/processor/template/alignment mismatch')
    historical = dict(index['identity']['source'])
    historical.pop('launch_provenance', None)
    if inputs.identity != historical:
        raise ValueError('Input policy, manifest, IDs or raw images differ from cache acquisition')
    result, eligible = {}, []
    for key in inputs:
        entries = index['entries'][key]
        if set(entries) != {'action', 'generic'}:
            raise ValueError('Both immutable cache kinds required')
        for entry in entries.values():
            # Recovered wrappers retain original absolute paths, so relocate only
            # the basename inside this known immutable cache's records directory.
            for field, hash_field in [('path', 'sha256'), ('diagnostics_path', 'diagnostics_sha256')]:
                path = index_path.parent / 'records' / Path(entry[field]).name
                if sha(path) != entry[hash_field]:
                    raise ValueError('Recovered cache bytes differ: ' + str(path))
        entry = entries['action']
        path = index_path.parent / 'records' / Path(entry['path']).name
        expected = provenance(inputs[key], **dict(artifact_pins, image_sha256=inputs.image_sha256[key]), **alignment)
        record = read_record(path, expected_provenance=expected)
        if record['sha256'] != entry['record_sha256']:
            raise ValueError('Cache payload digest differs')
        result[key] = str(path)
        if record['payload']['support']['supported']:
            eligible.append(key)
    return result, eligible


def measure_profile(model, trainer, callback, nl, nb, run_dir, identity, entered):
    """Disposable actual updates plus the longest scheduled input's full window.

    Optimizer/scheduler still use the original 261-update horizon. The extra
    worst-window probe is explicitly not a scientific schedule continuation.
    """
    import torch
    from grounded_norm_sft.runtime.model import set_train_mode
    from grounded_norm_sft.runtime.lora import adapter_sha256, adapter_tensors
    from grounded_norm_sft.runtime.train import _finite
    from grounded_norm_sft.constants import GRAD_CLIP
    initial = adapter_sha256(adapter_tensors(model))
    set_train_mode(model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    save(run_dir/'profile_progress.json', {'status':'running_disposable_profile','arm':trainer.schedule['arm'],
        'scientific_trained_artifact':False,'complete_update_measurements':rows,**identity})
    for u in range(2):
        before = time.monotonic()
        record = trainer.run_update(u)
        torch.cuda.synchronize()
        rows.append({'update': u, 'seconds': time.monotonic()-before,
                     'window_size': record['window_size']})
        save(run_dir/'profile_progress.json', {'status':'running_disposable_profile','arm':trainer.schedule['arm'],
            'scientific_trained_artifact':False,'complete_update_measurements':rows,**identity})
    used_nl = {r['normlens_id'] for r in trainer.schedule['rows']}
    used_nb = {r['normbank_id'] for r in trainer.schedule['rows']}
    lengths_nl = {k: len(nl[k].input_ids) for k in used_nl}
    lengths_nb = {k: len(nb[k].input_ids) for k in used_nb}
    # A long clean text input must not hide the largest perturbed visual input.
    # Probe complete source windows for NB and for NL at each mixer family.
    schedule_rows = trainer.schedule['rows']
    probes = [('normbank', max(schedule_rows, key=lambda r:(lengths_nb[r['normbank_id']],r['ordinal'])))]
    families = ('D','FA') if trainer.schedule['arm'] != 'B1' else (None,)
    for family in families:
        candidates = [r for r in schedule_rows if family is None or r['site_family']==family]
        probes.append(('normlens_'+str(family), max(candidates,key=lambda r:(lengths_nl[r['normlens_id']],r['ordinal']))))
    if hasattr(trainer, 'pair_neighbors'):
        paired_rows = [r for r in schedule_rows if r['normlens_id'] in trainer.pair_neighbors]
        probes.append(('longest_pair', max(paired_rows, key=lambda r: max(lengths_nl[r['normlens_id']], *(lengths_nl[k] for k in trainer.pair_neighbors[r['normlens_id']])))))
        probes.append(('largest_pair_degree', max(paired_rows, key=lambda r:len(trainer.pair_neighbors[r['normlens_id']]))))
    windows = {}
    for reason,row in probes:
        windows.setdefault(row['update'], []).append({'reason':reason,'ordinal':row['ordinal'],
            'normlens_id':row['normlens_id'],'normbank_id':row['normbank_id'],
            'site_family':row.get('site_family'),'site_layer':row.get('site_layer')})
    worst_measurements = []
    for update, reasons in sorted(windows.items()):
        worst = trainer.updates[update]
        trainer.optimizer.zero_grad(set_to_none=True)
        before = time.monotonic()
        trainer.window_loss_terms(worst)
        for name, parameter in trainer.named_params:
            if parameter.grad is None:
                raise ValueError('Missing gradient in longest-input window: '+name)
            _finite(parameter.grad, 'profile gradient '+name)
        torch.nn.utils.clip_grad_norm_(trainer.params, GRAD_CLIP, error_if_nonfinite=True)
        trainer.optimizer.step()
        trainer.scheduler.step()
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        worst_measurements.append({'source_update':update,'seconds':time.monotonic()-before,
                                   'reasons':reasons,'window_size':len(worst)})
        save(run_dir/'profile_progress.json', {'status':'running_disposable_profile','arm':trainer.schedule['arm'],
            'scientific_trained_artifact':False,'complete_update_measurements':rows,
            'worst_window_measurements':worst_measurements,**identity})
    worst_seconds = max(x['seconds'] for x in worst_measurements)
    load_seconds = identity['load_seconds']
    before = time.monotonic()
    ck = {'next_update': 2+len(windows), 'adapter_sha256': adapter_sha256(adapter_tensors(model))}
    dev_result = callback(-1, ck)
    torch.cuda.synchronize()
    dev_seconds = time.monotonic()-before
    if dev_result.get('status') == 'paused' or not isinstance(dev_result.get('cond_nll'), (int,float)):
        raise ValueError('Full native development/C2 timing did not complete')
    result = {'status': 'passed_disposable_arm_profile', 'scientific_trained_artifact': False,
        'arm': trainer.schedule['arm'], 'adapter_init_sha256': initial, 'complete_updates': 2,
        'complete_update_measurements': rows, 'total_schedule_updates': trainer.total_updates,
        'worst_window_passed': True, 'worst_window_measurements': worst_measurements,
        'worst_window_seconds': worst_seconds,
        'longest_input_tokens': max(max(lengths_nl.values()), max(lengths_nb.values())),
        'max_update_seconds': max([r['seconds'] for r in rows]+[worst_seconds]),
        'full_dev_seconds': dev_seconds, 'load_seconds': load_seconds,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'device_total_bytes': torch.cuda.get_device_properties(0).total_memory,
        'elapsed_seconds': time.monotonic()-entered, **identity,
        'note': 'Additional disposable optimizer windows cover longest NB and NL per mixer family; not a scientific schedule continuation. No adapter exported.'}
    if result['peak_reserved_bytes'] >= result['device_total_bytes']:
        raise ValueError('No memory headroom remains')
    save(run_dir/'profile.json', result)
    return result


def run(config, arm, admitted, *, resume, profile=False, export=False):
    sys.path.insert(0, str(admitted['port'] / 'src'))
    from grounded_norm_sft.runtime.model import prepare_process_env
    prepare_process_env()
    import importlib.metadata
    import subprocess
    import torch
    from grounded_norm_sft.runtime.model import (check_device, set_determinism,
        load_processor, load_model, receipt_chat_template_text, frozen_state_sha256,
        set_train_mode, NativeForward as CleanForward, TaskForward)
    from grounded_norm_sft.runtime.model import excluded_answer_ids
    from grounded_norm_sft.runtime.pins import verify_runtime_packages
    from grounded_norm_sft.runtime.lora import apply_lora
    from grounded_norm_sft.serializer import Serializer
    from grounded_norm_sft.schedules import build_training_schedule
    from grounded_norm_sft.interventions.data import ManifestInputs
    from grounded_norm_sft.interventions.cache import digest as native_digest
    from grounded_norm_sft.interventions.pipeline import Budget as HybridBudget
    from grounded_norm_sft.interventions.eta050 import validate_protocol
    from grounded_norm_sft.runtime.train import B1Trainer, Budget, TrainingRun, LR_SCHEDULE_VERSION
    from paired_hybrid_trainer import PairedHybridTrainer as HybridTrainer
    from grounded_norm_sft.interventions.training import CheckpointDev, train_model, REDUCTION
    from grounded_norm_sft.runtime.runner import _run_dev_eval
    from grounded_norm_sft.runtime.data_io import (load_normlens, split_rows, normlens_input,
                                                   scorer_labels, ImageLoader)
    from grounded_norm_sft.io_utils import write_once_json, read_json

    entered = time.monotonic()
    pins = admitted['pins']
    device = check_device()
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    environment = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    import hashlib
    env_hash = hashlib.sha256('\n'.join(environment).encode()).hexdigest()
    if (driver != pins['runtime_gates_open']['gpu_driver'] or
            env_hash != pins['runtime_gates_open']['container_or_env_hash']):
        raise ValueError('Current driver/environment differs from accepted tier')
    verify_runtime_packages(pins)
    # Package versions alone cannot prove decoded-pixel identity. Recheck the
    # actual installed Pillow/native-library bytes against the input audit.
    if sha(ROOT/'scripts/input_acceptance.py') != admitted['inputs']['script_sha256']:
        raise ValueError('Input-audit implementation changed after its receipt')
    from input_acceptance import verify_decoder
    decoder_receipt = resolve(config['decoder_receipt'])
    if sha(decoder_receipt) != admitted['inputs']['historical_decoder_receipt_sha256']:
        raise ValueError('Historical decoder receipt changed')
    decoder = verify_decoder(decoder_receipt)
    if decoder != admitted['inputs']['scientific_input_identity']['decoder']:
        raise ValueError('Current decoder bytes differ from the full input acceptance')
    determinism = set_determinism()
    processor, processor_report = load_processor(str(resolve(config['processor_dir'])), pins, require_pin=True)
    serializer = Serializer(processor)
    artifact_pins = dict(model_sha256=native_digest(pins['model']['safetensors_shard_sha256']),
        processor_sha256=pins['model']['processor_and_chat_template_sha256'],
        template_sha256=hashlib.sha256(receipt_chat_template_text(processor).encode()).hexdigest())
    alignment = dict(image_token_id=serializer.image_token_id, vision_start_id=serializer.vision_start_id,
                     vision_end_id=serializer.vision_end_id, merge_size=serializer.merge_size)
    data = config['data']
    if sha(resolve(config['operator_plan']['path'])) != config['operator_plan']['sha256']:
        raise ValueError('Original operator plan bytes differ')
    for name in ('normlens', 'normbank'):
        if sha(resolve(data[name + '_manifest'])) != config['data_sha256'][name]:
            raise ValueError('Manifest changed after acceptance')
    nl = ManifestInputs(resolve(data['normlens_manifest']), config['data_sha256']['normlens'], serializer,
        task='normlens', split='train', pins=artifact_pins, image_dir=resolve(data['normlens_image_dir']))
    dev = ManifestInputs(resolve(data['normlens_manifest']), config['data_sha256']['normlens'], serializer,
        task='normlens', split='dev', pins=artifact_pins, image_dir=resolve(data['normlens_image_dir']))
    nb = ManifestInputs(resolve(data['normbank_manifest']), config['data_sha256']['normbank'], serializer,
        task='normbank', split='train', pins=artifact_pins)
    train_paths, _ = build_cache(config['train_cache'], nl, artifact_pins, alignment)
    dev_paths, eligible = build_cache(config['dev_cache'], dev, artifact_pins, alignment)
    model, model_report = load_model(str(resolve(config['model_dir'])), pins)
    model, lora = apply_lora(model, 17)
    expected_init = None if profile else admitted['profile']['arms'][arm]['adapter_init_sha256']
    if expected_init is not None and lora['init_sha256'] != expected_init:
        raise ValueError('Initialization differs from matched measured profile')
    schedule = build_training_schedule(list(nl), list(nb), 17, 3, arm)
    if schedule['total_updates'] != 261:
        raise ValueError('Original 261-update horizon changed')
    tier = dict(port_pins_sha256=admitted['identity']['pins'], port_source_sha256=admitted['identity']['source'],
                native_acceptance_sha256=config['native_acceptance']['sha256'],
                input_acceptance_sha256=config['input_acceptance']['sha256'],
                input_contract_sha256=admitted['inputs']['input_contract_sha256'],
                matched_profile_sha256=None if profile else config['measured_profile']['sha256'])
    protocol = dict(hardware_port='srer_matched_port_v1', checkpoint_reduction=REDUCTION,
                    operator_plan_sha256=config['operator_plan']['sha256'], paired_grounding=config['paired_grounding'], **tier)
    run_dir = resolve(config['output_root']) / arm
    if profile:
        if resume:
            raise ValueError('Disposable profiles never resume scientific checkpoints')
        run_dir = resolve(config['output_root']) / 'profiles' / (arm+'_'+str(time.time_ns()))
        measured = {'max_update_seconds': 1, 'full_dev_seconds': 1}
    else:
        measured = admitted['profile']['arms'][arm]
    margin = config['budget']['safety_factor']
    seconds = config['budget']['wall_seconds'] - (time.monotonic() - entered)
    if seconds <= max(measured['max_update_seconds'], measured['full_dev_seconds']) * margin:
        raise ValueError('No measured update/dev reserve remains after startup')
    budget = HybridBudget(seconds/60, 0)
    profile_identity = {'port_source_sha256': admitted['identity']['source'],
        'port_pins_sha256': admitted['identity']['pins'],
        'input_acceptance_sha256': config['input_acceptance']['sha256'],
        'input_contract_sha256': admitted['inputs']['input_contract_sha256'],
        'paired_grounding':config['paired_grounding'], 'training_runner_sha256': sha(__file__), 'load_seconds': time.monotonic()-entered}
    def export_trainer(trainer):
        from grounded_norm_sft.interventions.export_pipeline import export_selected
        keys = config['export']['fixture_ids']
        if len(keys) < 2 or len(set(keys)) != len(keys) or any(k not in dev for k in keys):
            raise ValueError('At least two fixed development export fixtures required')
        return export_selected(model, trainer, run_dir, processor=processor,
            fixtures={key:dev[key] for key in keys}, base_dir=str(resolve(config['model_dir'])),
            processor_dir=str(resolve(config['processor_dir'])),
            destination=resolve(config['output_root'])/'exports'/arm, budget=budget,
            timeout=config['export']['child_timeout_seconds'], child_device='cuda:0',
            identity=dict(protocol=config['operator_plan']['sha256'], model=artifact_pins['model_sha256'],
                processor=artifact_pins['processor_sha256'], template=artifact_pins['template_sha256'], **tier))
    if arm == 'B1':
        # Use the original clean objective, forward and resumable clean-dev code.
        native = CleanForward(model, 'cuda')
        images = ImageLoader(resolve(data['normlens_image_dir']))
        excluded = excluded_answer_ids(processor_report['tokens'])
        fwd = TaskForward(serializer, native, images, grad=True, excluded_ids=excluded)
        fwd_eval = TaskForward(serializer, native, images, grad=False, excluded_ids=excluded)
        from grounded_norm_sft.runtime.data_io import normbank_input, normbank_target, normlens_target, load_normbank
        all_nl = load_normlens(resolve(data['normlens_manifest']), config['data_sha256']['normlens'])
        all_nb = load_normbank(resolve(data['normbank_manifest']), config['data_sha256']['normbank'])
        nl_rows, nb_rows, dev_rows = split_rows(all_nl, 'train'), split_rows(all_nb, 'train'), split_rows(all_nl, 'dev')
        trainer = B1Trainer([(n,p) for n,p in model.named_parameters() if p.requires_grad], fwd, schedule,
            {r['example_id']:normlens_input(r) for r in nl_rows}, {r['example_id']:normlens_target(r) for r in nl_rows},
            {r['example_id']:normbank_input(r) for r in nb_rows}, {r['example_id']:normbank_target(r) for r in nb_rows})
        identity = dict(arm=arm, seed=17, epochs=3, schedule_sha256=native_digest(schedule),
            adapter_init=lora['init_sha256'], lr_schedule_version=LR_SCHEDULE_VERSION,
            data_sha256=config['data_sha256'], protocol=protocol,
            support_cache_sha256=native_digest({}), supports_used_for_training=False, runtime_pins=pins)
        trainer.identity, trainer.arm, trainer.model = identity, arm, model
        if export:
            return export_trainer(trainer)
        clean_budget = Budget(seconds)
        def dev_fn(epoch, ck):
            return _run_dev_eval(model, run_dir/f'dev_epoch{epoch}', identity, epoch, ck,
                [normlens_input(r) for r in dev_rows], fwd_eval.with_meta('normlens'), scorer_labels(dev_rows),
                budget=clean_budget, reserve_s=margin*measured['full_dev_seconds'], provenance=tier)
        if profile:
            guard = model.register_forward_pre_hook(lambda *unused: budget.check())
            try:
                return measure_profile(model, trainer, dev_fn, nl, nb, run_dir, profile_identity, entered)
            finally:
                guard.remove()
        training = TrainingRun(run_dir, identity, trainer, dev_fn, budget=clean_budget,
            update_reserve_s=margin*measured['max_update_seconds'], dev_reserve_s=margin*measured['full_dev_seconds'])
        frozen = frozen_state_sha256(model)
        training.open(resume)
        if not resume:
            write_once_json(run_dir/'schedule.json', schedule)
            write_once_json(run_dir/'frozen-state.json', frozen)
        elif read_json(run_dir/'frozen-state.json', verify=True) != frozen:
            raise ValueError('Frozen model differs on resume')
        set_train_mode(model)
        result = training.run()
        if frozen_state_sha256(model) != frozen:
            raise ValueError('Frozen base weights changed')
        if result['status'] == 'complete':
            result['selection'] = training.select()
        result['run_dir'] = str(run_dir)
    else:
        amendment = dict(config['training_amendment'])
        for role in ('diagnostic', 'original_potency', 'user_approval'):
            amendment[role] = dict(amendment[role], path=str(resolve(amendment[role]['path'])))
        dose = validate_protocol(amendment)
        trainer = HybridTrainer(model, schedule, nl, nl.targets, nb, nb.targets,
            cache_paths=train_paths, pins=artifact_pins, image_sha256=nl.image_sha256,
            alignment_ids=alignment, protocol_identity=protocol, eta=.5, dose_protocol=dose,
            pair_protocol_path=resolve(config['paired_grounding']['protocol']['path']),
            pair_protocol_sha256=config['paired_grounding']['protocol']['sha256'])
        if export:
            return export_trainer(trainer)
        from grounded_norm_sft.interventions.potency import assignments
        callback = CheckpointDev(model, dev, dev_paths, assignments(eligible), run_dir/'dev',
            pins=artifact_pins, alignment_ids=alignment, seed=17,
            operator_sha256=config['operator_plan']['sha256'], arm=arm, budget=budget, dose_protocol=dose)
        if profile:
            guard = model.register_forward_pre_hook(lambda *unused: budget.check())
            try:
                return measure_profile(model, trainer, callback, nl, nb, run_dir, profile_identity, entered)
            finally:
                guard.remove()
        result = train_model(model, trainer, callback, run_dir, budget=budget, resume=resume,
            update_reserve_s=margin*measured['max_update_seconds'], dev_reserve_s=margin*measured['full_dev_seconds'])
    result.update(arm=arm, source_tier=tier, device=device,
                  export_status='not_exported; selected_adapter and verified PEFT export still required')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--arm', required=True, choices=('B1','H-T','H-R'))
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--mode', choices=('train','profile','export'), default='train')
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    admitted = validate(config, ROOT, args.arm, require_profile=args.mode != 'profile',
                        require_training_budget=args.mode == 'train')
    if args.check:
        print(json.dumps({'status':'launch_evidence_validated_no_model_loaded', 'arm':args.arm,
                          'identity':admitted['identity']}))
        return
    attempt = resolve(config['output_root']) / ('attempt_'+args.arm+'_'+str(time.time_ns())+'.json')
    try:
        result = run(config, args.arm, admitted, resume=args.resume, profile=args.mode == 'profile',
                     export=args.mode == 'export')
    except Exception as exc:
        save(attempt, {'status':'failed', 'error_type':type(exc).__name__, 'error':str(exc)})
        raise
    save(attempt, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
