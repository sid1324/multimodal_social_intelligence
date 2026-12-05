"""CPU protocol invariants. No model weights or GPU calls."""
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from grounded_norm_sft.hashing import sha256_text
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime import ego_generation_diagnostic as D
from grounded_norm_sft.runtime.errors import RuntimeContractError


class Serializer:
    def ego(self, task, item_id, text, image, *, text_only, visual_range=None):
        assert (image is None) == text_only
        return SimpleNamespace(prompt_sha256=sha256_text(text), input_ids=list(text),
                               num_visual_tokens=0 if text_only else 512, text=text)


def fixture():
    inp = E.EgoInput('a', ('wave', 'leave', 'photo', 'help', ''), ('',) * 5)
    ser = Serializer()
    ss = D.serialize_tasks(inp, object(), ser)
    def record(s, cap=256):
        return dict(raw='[1]', max_new_tokens=cap, prompt_sha256=s.prompt_sha256,
                    num_prompt_tokens=len(s.input_ids), num_visual_tokens=s.num_visual_tokens,
                    native_eos_ids=[248044], terminator_id=248046)
    primary = dict(id='a', schema=E.PRED_SCHEMA, arm='B0', seed=None,
                   **{t: record(s) for t, s in ss.items()})
    return inp, ser, primary, record


def test_frozen_protocol_no_tuning():
    assert D.validate_protocol(D.protocol_document()) == D.protocol_document()
    changed = D.protocol_document()
    changed['caps'] = [256, 1024, 256]
    with pytest.raises(RuntimeContractError):
        D.validate_protocol(changed)


def test_reuse_no_generation_and_single_factors():
    inp, ser, primary, record = fixture()
    calls = []
    for condition in D.CONDITIONS:
        cap = 512 if condition == 'cap512_only' else 256
        def generate(s):
            calls.append(s)
            return record(s, cap)
        row = D.condition_row(inp, object(), ser, generate, condition, primary, 'B0', None)
        assert row['schema'] != E.PRED_SCHEMA and row['schema'] != E.DIAG_SCHEMA
        assert 'best' not in row and 'candidates' not in row
        assert row['reused'] == (condition == 'original256_reused')
        if condition == 'original256_reused':
            assert not calls and row['results']['sensible'] is primary['sensible']
        elif condition == 'cap512_only':
            assert all(not s.text.endswith(D.SUFFIX) for s in calls)
            assert row['results']['sensible']['prompt_sha256'] == primary['sensible']['prompt_sha256']
        else:
            assert all(s.text.endswith(D.SUFFIX) for s in calls[-2:])
            assert "Behavior options: " in calls[-2].text
    assert len(calls) == 4


@pytest.mark.parametrize('field,value', [('max_new_tokens', 512), ('prompt_sha256', 'bad'),
                                          ('num_visual_tokens', 0), ('num_prompt_tokens', 1)])
def test_reused_control_binding(field, value):
    inp, ser, primary, record = fixture()
    primary['sensible'][field] = value
    with pytest.raises(RuntimeContractError):
        D.condition_row(inp, object(), ser, lambda s: record(s, 512), 'cap512_only', primary, 'B0', None)


def test_eos_match_and_same_b1_support():
    inp, ser, primary, record = fixture()
    primary.update(arm='B1', seed=17)
    row = D.condition_row(inp, object(), ser, lambda s: record(s, 512), 'cap512_only', primary, 'B1', 17)
    assert row['arm'] == 'B1' and row['seed'] == 17
    def wrong(s):
        return {**record(s, 512), 'terminator_id': 123}
    with pytest.raises(RuntimeContractError):
        D.condition_row(inp, object(), ser, wrong, 'cap512_only', primary, 'B1', 17)


def test_condition_resume_separate_identity(tmp_path):
    inp, ser, primary, record = fixture()
    calls = []
    for _ in range(2):
        for condition in D.CONDITIONS:
            def process(i):
                calls.append(condition)
                return D.condition_row(inp, object(), ser, lambda s: record(s, 512 if condition == 'cap512_only' else 256),
                                       condition, primary, 'B0', None)
            run = E.EgoRun(tmp_path / condition, {'condition': condition}, ['a'], set(), process, ())
            run.open()
            assert run.run()['status'] == 'items_complete'
            run.finalize({})
    assert calls == list(D.CONDITIONS)
    wrong = E.EgoRun(tmp_path / 'cap512_only', {'condition': 'concise256_only'}, ['a'], set(), lambda i: {}, ())
    with pytest.raises(RuntimeContractError):
        wrong.open()


PROC = Path(os.environ.get('GN_PROCESSOR_DIR', '/tmp/gn-qwen-processor'))


@pytest.mark.skipif(not PROC.is_dir(), reason='pinned processor not staged')
def test_actual_processor_prompt_and_visual_invariance():
    from PIL import Image
    import torch
    from grounded_norm_sft.runtime.model import load_processor
    from grounded_norm_sft.runtime.pins import load_pins
    from grounded_norm_sft.serializer import Serializer as ActualSerializer
    proc, _ = load_processor(str(PROC), load_pins()[0], require_pin=False)
    E.configure_ego_processor(proc)
    inp, _, _, _ = fixture()
    image = Image.new('RGB', (1024, 512), (10, 20, 30))
    ser = ActualSerializer(proc, max_tokens=2048)
    original = D.serialize_tasks(inp, image, ser)
    cap_only = D.serialize_tasks(inp, image, ser)
    concise = D.serialize_tasks(inp, image, ser, concise=True)
    for t in D.TASKS:
        a, b, c = original[t], cap_only[t], concise[t]
        assert a.rendered.encode() == b.rendered.encode() and a.expanded.encode() == b.expanded.encode()
        assert a.input_ids == b.input_ids and a.prompt_sha256 == b.prompt_sha256
        assert a.prompt_sha256 != c.prompt_sha256
        assert a.num_visual_tokens == b.num_visual_tokens == c.num_visual_tokens
        assert len(c.input_ids) <= 2048
        if t == 'sensible':
            assert a.num_visual_tokens == 512
            for k in ('pixel_values', 'image_grid_thw'):
                assert torch.equal(a.model_inputs[k], c.model_inputs[k])
        else:
            assert a.num_visual_tokens == 0


def test_explicit_gate_scope_and_launcher_command():
    from test_runtime_ego import ego_launch, chk
    from grounded_norm_sft.runtime.errors import GateError
    from grounded_norm_sft.runtime.launcher import render_script
    args = dict(diagnostic_protocol=D.PROTOCOL, primary_manifest_path='/primary.json',
                primary_manifest_sha256='1' * 64, protocol_manifest_path='/protocol.json',
                protocol_manifest_sha256='2' * 64)
    launch = ego_launch('ego_eval', cohort='diag32', **args)
    assert chk(launch)['phase'] == 'ego_eval'
    script = render_script(launch, '/launch.json')
    assert 'ego-generation-diagnostic --launch' in script
    for phase, cohort in [('ego_eval', 'full400'), ('ego_profile_preseal', 'profile5')]:
        with pytest.raises(GateError, match='diagnostic scope'):
            chk(ego_launch(phase, cohort=cohort, **args))
    launch['job']['time_limit_minutes'] = 361
    with pytest.raises(GateError, match='six hours'):
        chk(launch)


def test_complete_command_fixture_and_resume(tmp_path, monkeypatch):
    """Exercise command through frozen control binding, all three runs and restart, on CPU."""
    from grounded_norm_sft.runtime import runner, gates, export, train, RUNTIME_VERSION
    from grounded_norm_sft import serializer as serializer_module
    from grounded_norm_sft.prompts import verify_ego_template_hashes
    from grounded_norm_sft.io_utils import write_once_json, read_json
    from grounded_norm_sft.hashing import sha256_file
    inp, ser, prototype, record = fixture()
    ids = [f'id-{i}' for i in range(400)]
    ids_doc = {'ids': ids, 'diagnostic_ids': ids[:32]}
    inputs = {i: E.EgoInput(i, inp.behaviors, inp.justifications) for i in ids}
    sheets = {i: {'id': i, 'status': 'ok', 'sheet_sha256': 's'} for i in ids}
    pairing = dict(runtime_version=RUNTIME_VERSION, phase='ego_eval', arm='B0', seed=None,
                   source_sha256='s', ids_manifest_sha256='i', sheet_manifest_sha256='h', pins_sha256='p',
                   seal_a_sha256='a', adapter_dir=None, adapter_export_report_sha256=None,
                   max_new_tokens=256, max_prompt_tokens=2048, template_sha256=verify_ego_template_hashes())
    def primary_row(i):
        return {**prototype, 'id': i}
    primary_run = E.EgoRun(tmp_path / 'primary', {**pairing, 'cohort': 'full400'}, ids, set(), primary_row, ())
    primary_run.open()
    primary_run.run()
    gc = {'eos_token_id': 248044}
    primary_run.finalize({'native_generation_config': gc})
    primary_manifest = tmp_path / 'primary/manifest.json'
    protocol = tmp_path / 'protocol.json'
    write_once_json(protocol, D.protocol_document())
    launch = {'phase': 'ego_eval', 'arm': 'B0', 'seed': None, 'seal_a': {'sha256': 'a'},
              'ego': {'diagnostic_protocol': D.PROTOCOL, 'cohort': 'diag32',
                      'protocol_manifest_path': str(protocol), 'protocol_manifest_sha256': sha256_file(protocol),
                      'ids_manifest_path': 'unused', 'ids_manifest_sha256': 'i', 'source_path': 'unused',
                      'source_sha256': 's', 'sheet_manifest_path': 'unused', 'sheet_manifest_sha256': 'h',
                      'primary_manifest_path': str(primary_manifest), 'primary_manifest_sha256': sha256_file(primary_manifest),
                      'max_prompt_tokens': 2048, 'first_item_reserve_minutes': 1}}
    ctx = SimpleNamespace(out_root=tmp_path / 'output', pins_sha256='p', provenance=lambda: {'fixture': True})
    monkeypatch.setattr(gates, 'load_launch', lambda p: (launch, 'unused'))
    monkeypatch.setattr(gates, 'deadline_seconds', lambda l: 1000)
    monkeypatch.setattr(runner, 'setup', lambda *a: ctx)
    monkeypatch.setattr(runner, '_stack', lambda c: {'model': SimpleNamespace(eval=lambda: None),
                         'processor': SimpleNamespace(tokenizer=object()),
                         'processor_report': {'tokens': {'assistant_turn_terminator': {'id': 248046}}}})
    monkeypatch.setattr(export, 'assert_native_source', lambda m: {})
    monkeypatch.setattr(E, 'load_ids_manifest', lambda *a: ids_doc)
    monkeypatch.setattr(E, 'load_inputs', lambda *a: inputs)
    monkeypatch.setattr(E, 'load_sheet_manifest', lambda *a: sheets)
    monkeypatch.setattr(E, 'configure_ego_processor', lambda p: {})
    monkeypatch.setattr(E.SheetLoader, 'load', lambda *a: object())
    monkeypatch.setattr(serializer_module, 'Serializer', lambda *a, **kw: ser)
    monkeypatch.setattr(train, 'Budget', lambda *a: SimpleNamespace(allows=lambda reserve: True))
    calls = []
    class Generator:
        def __init__(self, m, tok, term, device, cap):
            self.cap, self.generation_config = cap, gc
        def __call__(self, s):
            calls.append((self.cap, s.text.endswith(D.SUFFIX)))
            return record(s, self.cap)
    monkeypatch.setattr(E, 'NativeGenerator', Generator)
    first = D.ego_generation_diagnostic('unused')
    assert first['status'] == 'complete'
    assert len(calls) == 32 * 2 * 2
    assert calls[:64] == [(512, False)] * 64
    assert calls[64:] == [(256, True)] * 64
    second = D.ego_generation_diagnostic('unused')
    assert second['out'] == first['out'] and len(calls) == 128
    freeze = read_json(Path(first['out']) / 'frozen_comparison.json', verify=True)
    assert len(freeze['prompt_bindings']) == 32
    for condition in D.CONDITIONS:
        man = read_json(Path(first['out']) / condition / 'manifest.json', verify=True)
        assert man['predicted'] == 32 and man['complete'] is True
