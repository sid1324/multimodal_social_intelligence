"""Authored launch templates satisfy runner-only requirements without loading a model."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def template(name):
    return json.loads((ROOT / 'configs' / (name + '.template.json')).read_text())


@pytest.mark.parametrize('name', ['b0_dev_launch_v1', 'b1_dev_launch_v1'])
def test_eval_template_has_explicit_first_forward_reserve(name):
    launch = template(name)
    reserve = launch['eval']['first_forward_reserve_minutes']
    assert isinstance(reserve, (int, float)) and not isinstance(reserve, bool)
    assert 0 < reserve < launch['job']['time_limit_minutes'] - launch['job']['stop_margin_minutes']


def test_export_trust_root_contains_training_run():
    train = template('b1_train_launch_v1')
    export = template('b1_export_launch_v1')
    run = Path(train['paths']['output_root']) / 'b1_seed17_e1_example'
    # runner.export_verify derives checkpoint.parent.parent and requires a strict descendant.
    checkpoint = run / 'checkpoints' / 'epoch1'
    assert checkpoint.parent.parent.is_relative_to(Path(export['paths']['output_root']))
    assert checkpoint.parent.parent != Path(export['paths']['output_root'])


@pytest.mark.parametrize('arm', ['b0', 'b1'])
def test_aggregate_ego_primary_and_subsequent_diagnostics(arm):
    full = template(f'ego_{arm}_full400_aggregate100gpuh')
    diag = template(f'ego_{arm}_diag32_aggregate100gpuh')
    assert full['queue_policy'] == diag['queue_policy'] == 'held_afterok_root_release'
    assert full['job']['time_limit_minutes'] == 240
    assert full['job']['stop_margin_minutes'] == 10
    assert full['ego']['sheet_manifest_path'].endswith('ego-sheets-full400-44a7b0eff98e8f6d.jsonl')
    assert full['ego']['sheet_manifest_sha256'] == diag['ego']['sheet_manifest_sha256']
    assert full['arm'] == diag['arm'] and full['seed'] == diag['seed']
    assert full['ego'].get('adapter_dir') == diag['ego'].get('adapter_dir')
    assert diag['ego']['cohort'] == 'diag32'
    assert diag['ego']['primary_manifest_path'] is None
    assert diag['ego']['primary_manifest_sha256'] is None
    assert diag['job']['time_limit_minutes'] is None
    assert full['authorization']['reservation_id'] is None
