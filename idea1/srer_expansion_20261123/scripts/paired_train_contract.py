"""Fail-closed launch contract for the SRER hardware-port training tier.

No historical Seal B or acceptance result is rewritten. This contract binds a new
port, native acceptance, complete-input audit and measured budget explicitly.
Imports only the standard library so admission can be tested without a GPU.
"""
import hashlib
import ast
import json
import math
from datetime import datetime, timezone
from pathlib import Path

CHECKS = ('native_inventory_alignment', 'source_algebra', 'prefix_isolation',
          'endpoint_gradients', 'checkpointing_sequential_equivalence',
          'same_environment_resume', 'native_disabled_repeats', 'bf16_native_reference')
RECIPE = {'seed': 17, 'epochs': 3, 'total_updates': 261, 'eta': 0.5,
          'arms': ['B1', 'H-T', 'H-R'],
          'selection': 'min dev cond NLL, ties -> earlier epoch'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def artifact(spec, base):
    if not isinstance(spec, dict) or not spec.get('path') or not spec.get('sha256'):
        raise ValueError('Required evidence artifact is not populated')
    path = Path(spec['path'])
    if not path.is_absolute():
        base = Path(base)
        # Original native acceptance records paths relative to the workspace
        # launch cwd, including the study directory name. Do not rewrite those
        # immutable receipts or accidentally prefix the study name twice.
        path = (base.parent / path if path.parts[0] == base.name else base / path)
    if sha(path) != spec['sha256']:
        raise ValueError('Evidence bytes differ: ' + str(path))
    return path, json.loads(path.read_text())


def source_digest(port):
    files = {str(p.relative_to(port)): sha(p) for p in sorted((Path(port) / 'src').rglob('*.py'))}
    if not files:
        raise ValueError('Empty runtime source tree')
    return digest(files)


def check_native(config, root):
    port = Path(config['port_root'])
    if not port.is_absolute():
        port = root / port
    pins_path = port / 'configs/runtime_pins.json'
    pin_hash = sha(pins_path)
    code_hash = source_digest(port)
    if config.get('port_pins_sha256') != pin_hash or config.get('port_source_sha256') != code_hash:
        raise ValueError('Current port source/pins differ from launch')
    _, summary = artifact(config.get('native_acceptance'), root)
    if (summary.get('status') != 'native_checks_completed_review_required_before_training'
            or summary.get('port_pins_sha256') != pin_hash):
        raise ValueError('Native acceptance did not complete on this port')
    _, acceptance = artifact(summary.get('native_acceptance'), root)
    if (acceptance.get('fixture_mode') is not False or
            acceptance.get('evidence_kind') != 'real_9b_native_training_acceptance' or
            acceptance.get('scientific_trained_artifact') is not False or
            acceptance.get('port_pins_sha256') != pin_hash):
        raise ValueError('Real pinned 9B native acceptance required')
    if (digest(summary.get('source_sha256', {})) != code_hash or
            acceptance.get('source_sha256') != summary.get('source_sha256')):
        raise ValueError('Native acceptance is not bound to the complete current source tree')
    if set(acceptance.get('checks', {})) != set(CHECKS):
        raise ValueError('Incomplete native acceptance checks')
    for name in CHECKS:
        check = acceptance['checks'][name]
        if check.get('exit_code') != 0:
            raise ValueError('Native check failed: ' + name)
        _, evidence = artifact(check['evidence'], root)
        if evidence.get('fixture_mode') is not False or evidence.get('check') != name:
            raise ValueError('Wrong native check evidence: ' + name)
    return port, json.loads(pins_path.read_text()), {'pins': pin_hash, 'source': code_hash}


def validate(config, root, arm, *, require_profile=True, require_training_budget=True, now=None):
    root = Path(root)
    if config.get('schema') != 'srer_paired_grounding_train_v1' or config.get('recipe') != RECIPE:
        raise ValueError('Recipe differs from original single-seed three-epoch comparison')
    if arm not in RECIPE['arms']:
        raise ValueError('Unknown arm')
    if config.get('training_runner_sha256') != sha(Path(__file__).with_name('paired_train_matched.py')):
        raise ValueError('Training runner differs from reviewed launch')
    pair = config['paired_grounding']
    _, protocol = artifact(pair['protocol'], root)
    if protocol['schema'] != 'paired_grounding_training_v1' or protocol['manifest_sha256'] != config['data_sha256']['normlens']:
        raise ValueError('Pair manifest identity mismatch')
    for name, expected in pair['implementation'].items():
        if name not in ('paired_hybrid_trainer.py', 'paired_grounding_objective.py') or sha(root/'scripts'/name) != expected:
            raise ValueError('Paired implementation changed')
    _, acceptance = artifact(pair['native_update_resume'], root)
    if acceptance.get('status') != 'passed_disposable_pair_update_resume' or acceptance.get('exact_checkpoint_replay') is not True:
        raise ValueError('Missing real pair update/resume acceptance')
    if acceptance['objective_sha256'] != pair['implementation']['paired_grounding_objective.py']:
        raise ValueError('Auxiliary changed since acceptance')
    # Train-only semantic pair validation is independent of model predictions.
    manifest_path = Path(config['data']['normlens_manifest'])
    if not manifest_path.is_absolute(): manifest_path = root/manifest_path
    if sha(manifest_path) != protocol['manifest_sha256']: raise ValueError('Pair source changed')
    records = {r['example_id']:r for r in map(json.loads, manifest_path.open())}
    for key, partners in protocol['neighbors'].items():
        a = records[key]
        for other in partners:
            b = records[other]
            if a['split'] != 'train' or b['split'] != 'train' or a['action'] != b['action'] or a['group_id'] == b['group_id'] or a['unique_mode'] is None or b['unique_mode'] is None or a['unique_mode'] == b['unique_mode']:
                raise ValueError('Invalid real same-action training pair')
    deadline = datetime.fromisoformat(config['deadline_utc'])
    if deadline.tzinfo is None:
        raise ValueError('Timezone-aware deadline required')
    now = now or datetime.now(timezone.utc)
    if deadline <= now:
        raise ValueError('Study deadline passed')
    wall = config.get('budget', {}).get('wall_seconds')
    if not isinstance(wall, (int,float)) or not math.isfinite(wall) or not 0 < wall <= (deadline-now).total_seconds():
        raise ValueError('Launch walltime must fit the remaining study deadline')
    port, pins, identity = check_native(config, root)
    _, inputs = artifact(config.get('input_acceptance'), root)
    scientific = inputs.get('scientific_input_identity', {})
    if (inputs.get('schema') != 'srer_input_acceptance_v1' or inputs.get('status') != 'passed' or
            inputs.get('input_contract_sha256') != digest(scientific) or
            inputs.get('historical_fixture', {}).get('exact_pixel_tensor_and_token_parity') is not True):
        raise ValueError('Full input audit and historical pixel parity not accepted')
    for split, count in [('train',1395), ('dev',296)]:
        if (inputs.get('splits', {}).get(split, {}).get('items') != count or
                inputs['splits'][split].get('cache_records_verified') != 2*count):
            raise ValueError('Incomplete source input/cache population')
    if inputs.get('manifest_sha256') != config['data_sha256']:
        raise ValueError('Input audit data differs from launch')
    if (inputs.get('artifact_pins', {}).get('model_sha256') != digest(pins['model']['safetensors_shard_sha256']) or
            inputs['artifact_pins'].get('processor_sha256') != pins['model']['processor_and_chat_template_sha256']):
        raise ValueError('Input audit model/processor differs from accepted tier')
    for relative, expected in scientific.get('unchanged_source_sha256', {}).items():
        if sha(port/relative) != expected:
            raise ValueError('Scientific input source changed: '+relative)
    if not scientific.get('unchanged_source_sha256'):
        raise ValueError('Input source binding missing')
    tree = ast.parse((port/'src/grounded_norm_sft/runtime/model.py').read_text())
    tree.body = [n for n in tree.body if not (isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='check_device')]
    non_device = hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
    if non_device != scientific.get('non_device_model_ast_sha256'):
        raise ValueError('Runtime changed outside the accepted device gate')
    profile = None
    if require_profile:
        _, profile = artifact(config.get('measured_profile'), root)
        if (profile.get('status') != 'passed_matched_complete_updates_and_worst_window' or
                profile.get('port_source_sha256') != identity['source'] or
                profile.get('port_pins_sha256') != identity['pins'] or
                profile.get('training_runner_sha256') != config['training_runner_sha256'] or
                profile.get('input_contract_sha256') != inputs['input_contract_sha256'] or
                profile.get('input_acceptance_sha256') != config['input_acceptance']['sha256']):
            raise ValueError('Measured complete-update/worst-window profile not accepted')
        measurements = profile.get('arms', {})
        if any(m.get('paired_grounding') != pair for m in measurements.values()):
            raise ValueError('Profile auxiliary identity differs')
        if not {'B1', 'H-T'}.issubset(measurements) or arm not in measurements:
            raise ValueError('Matched B1/H-T profiles required before scientific training')
        initial = {measurements[a]['adapter_init_sha256'] for a in measurements}
        if len(initial) != 1:
            raise ValueError('Arm initializations differ')
        for name, measurement in measurements.items():
            if measurement.get('complete_updates', 0) < 2 or measurement.get('worst_window_passed') is not True:
                raise ValueError('Incomplete optimizer/worst-window measurement for ' + name)
            for key in ('max_update_seconds', 'full_dev_seconds', 'load_seconds', 'peak_reserved_bytes'):
                value = measurement.get(key)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError('Missing positive measured ' + key)
        budget = config['budget']
        if budget.get('safety_factor', 0) < 1.25 or budget.get('wall_seconds', 0) <= 0:
            raise ValueError('Measured budget and >=25% margin required')
        selected = budget.get('planned_arms', [])
        if selected not in (['B1', 'H-T'], ['B1', 'H-T', 'H-R']):
            raise ValueError('Priority order must retain matched B1/H-T pair')
        if arm not in selected:
            raise ValueError('Arm has no complete-run budget reservation')
        projected = 0.0
        for name in selected:
            m = measurements.get(name)
            if m is None:
                raise ValueError('No measured profile for a planned arm')
            projected += budget['safety_factor'] * (261*m['max_update_seconds'] +
                (3 if name == 'B1' else 4)*m['full_dev_seconds'] + m['load_seconds'])
        reserve = budget.get('evaluation_and_report_reserve_seconds', 0)
        if require_training_budget and (reserve < 10800 or projected + reserve > (deadline-now).total_seconds()):
            raise ValueError('Complete matched training plus evaluation/report reserve does not fit deadline')
    return {'port': port, 'pins': pins, 'identity': identity, 'profile': profile, 'inputs': inputs}
