"""CPU-only checks for the bounded exact-RGB media subtype."""
import copy
import datetime as dt
import json
from pathlib import Path

import pytest

from grounded_norm_sft.runtime import gates, media
from grounded_norm_sft.runtime.errors import GateError

ROOT = Path(__file__).resolve().parents[1]


def template():
    return json.loads((ROOT / 'configs/normlens_rgb_reaudit_v1.template.json').read_text())


def test_subtype_gates_without_model_or_seal(monkeypatch):
    monkeypatch.setattr(gates, '_job', lambda *a: None)
    monkeypatch.setattr(gates, '_authorization', lambda *a: None)
    launch = template()
    out = gates._check_media(gates._Collector(), launch, {}, 'pins', None, False,
                             dt.datetime.now(dt.timezone.utc), False)
    assert out['operation'] == 'normlens_rgb_reaudit'
    assert out['model_pins_checked'] is False


@pytest.mark.parametrize('section,key,value', [
    ('media', 'legacy_sha256', '0' * 64), ('media', 'expected_images', 1741),
    ('media', 'dataset_dir', 'other'), ('media', 'decoder_receipt_sha256', '0' * 64),
    ('job', 'time_limit_minutes', 11), ('job', 'stop_margin_minutes', 1),
    ('media', 'out_dir', '/tmp/out'), ('media', 'operation', 'unapproved'),
])
def test_subtype_rejects_scope_changes(monkeypatch, section, key, value):
    monkeypatch.setattr(gates, '_job', lambda *a: None)
    monkeypatch.setattr(gates, '_authorization', lambda *a: None)
    launch = template()
    launch[section][key] = value
    with pytest.raises(GateError):
        gates._check_media(gates._Collector(), launch, {}, 'pins', None, False,
                           dt.datetime.now(dt.timezone.utc), False)


@pytest.mark.parametrize('blocked,status', [(False, 'complete'), (True, 'incomplete')])
def test_existing_comparison_dispatch_and_blocked_status(tmp_path, monkeypatch, blocked, status):
    from grounded_norm_sft.data import prepare
    launch = template()
    launch['authorization']['reservation_id'] = '123456789012abc'
    launch['media']['out_dir'] = str(tmp_path / 'comparison')
    identity = {'pillow': '13.0.0', 'libjpeg_turbo': '3.2.0'}
    monkeypatch.setattr(gates, 'rgb_decoder_identity', lambda p: identity)
    calls = []

    def compare(*args):
        calls.append(args)
        return {'blocked': blocked, 'decoder': identity}

    monkeypatch.setattr(prepare, 'compare_legacy', compare)
    result = media._rgb_reaudit(launch, 'launch', 'pins', {}, {}, {}, 0, 480, lambda: 1)
    assert calls == [('data/raw/normlens', 'private/legacy_exact_rgb_v1.jsonl',
                      str(tmp_path / 'comparison'), 1742)]
    assert result['status'] == status
    assert Path(result['run_receipt']).exists()


def test_deadline_never_calls_comparison(tmp_path, monkeypatch):
    launch = template()
    launch['authorization']['reservation_id'] = 'deadline123456'
    launch['media']['out_dir'] = str(tmp_path / 'comparison')
    monkeypatch.setattr(gates, 'rgb_decoder_identity', lambda p: {})
    result = media._rgb_reaudit(launch, 'launch', 'pins', {}, {}, {}, 0, 1, lambda: 2)
    assert result['status'] == 'incomplete'
    assert 'time cap' in result['reason']
    assert not (tmp_path / 'comparison').exists()
