"""Actual hybrid update -> ordinary PEFT -> isolated native HF reloads on CPU."""
import json
from copy import deepcopy
import pytest
import torch
from test_interventions_reference import setup
from test_interventions_trainer import fixture
from grounded_norm_sft.interventions.exporting import export_native_adapter
from grounded_norm_sft.runtime.errors import ExportError


class SyntheticProcessorAssets:
    """Synthetic serializer has no real tokenizer assets; save its explicit test identity."""
    class tokenizer:
        eos_token_id = None
        pad_token_id = None

    def save_pretrained(self, path):
        (path / 'synthetic_processor.json').write_text(json.dumps({'synthetic_fixture_only': True}))


@pytest.mark.parametrize('eta',[.25,.5])
def test_real_hybrid_update_fresh_native_export(setup, tmp_path, eta):
    base_dir = tmp_path / 'pristine_base'
    setup[0].save_pretrained(base_dir, safe_serialization=True)
    from test_eta050_training import spec
    from grounded_norm_sft.interventions.eta050 import validate_protocol
    protocol=validate_protocol(spec()) if eta==.5 else None
    trainer = fixture(setup, tmp_path / 'train', eta=eta, epochs=3, dose_protocol=protocol)
    consumer=dict(code_root='/synthetic-export-consumer',source_snapshot_sha256='e'*64,source_manifest_sha256='f'*64)
    before = {n: p.clone() for n, p in trainer.named_params}
    trainer.run_update(0)
    assert any(not torch.equal(before[n], p) for n, p in trainer.named_params)
    assert any(torch.count_nonzero(p) for n, p in trainer.named_params if 'lora_B' in n)
    modes = [m.training for m in trainer.model.modules()]
    assert len(set(modes)) == 2
    relocation_events = []
    def relocate(model):
        assert (tmp_path / 'export' / 'adapter_model.safetensors').exists()
        assert (tmp_path / 'export' / 'synthetic_processor.json').exists()
        relocation_events.append('after_save_before_children')
        model.to('cpu')
    report = export_native_adapter(trainer.model, tmp_path / 'export', base_dir=base_dir,
        processor=SyntheticProcessorAssets(), fixture_only=True, fixtures=dict(trainer.nl_in),
        source_relocator=relocate, identity={'protocol': 'synthetic-tiny-export', 'model': 'pristine-local-fixture',
                  'processor': 'synthetic-fixture', 'template': 'synthetic-fixture',
                  **{'export_consumer_'+key:value for key,value in consumer.items()},
                  'dose_protocol':json.dumps(protocol.as_dict() if protocol else None,sort_keys=True)})
    assert {key:report['identity']['export_consumer_'+key] for key in consumer}==consumer
    assert json.loads(report['identity']['dose_protocol'])==(protocol.as_dict() if protocol else None)
    assert trainer.eta==eta
    assert relocation_events == ['after_save_before_children']
    assert report['lifecycle']['source_devices_before_children'] == ['cpu']
    assert report['processor_assets']['fixture_only']
    assert modes == [m.training for m in trainer.model.modules()]
    assert report['passed'] and report['native_repeat_floor'] == 0
    assert len(report['reloads']) == 2
    assert all(r['adapter']['bitwise_equal'] and r['project_imports'] == [] for r in report['reloads'])
    assert (tmp_path / 'export' / 'adapter_model.safetensors').is_file()
    assert (tmp_path / 'export' / 'synthetic_processor.json').is_file()
    print(json.dumps(report, sort_keys=True))


def test_export_fails_closed_before_saving(setup, tmp_path):
    base_dir = tmp_path / 'base'
    setup[0].save_pretrained(base_dir)
    trainer = fixture(setup, tmp_path / 'train')
    options = dict(base_dir=base_dir, processor=SyntheticProcessorAssets(), fixture_only=True,
                   fixtures=dict(trainer.nl_in), identity={k: 'synthetic' for k in ('protocol', 'model', 'processor', 'template')})
    with pytest.raises(ExportError, match='identities'):
        export_native_adapter(trainer.model, tmp_path / 'empty_identity', **dict(options, identity={}))
    with pytest.raises(ExportError, match='fixture IDs'):
        export_native_adapter(trainer.model, tmp_path / 'empty', **dict(options, fixtures={}))
    sample = deepcopy(trainer.nl_in['sample'])
    sample.model_inputs['pixel_values'][0, 0] = float('nan')
    with pytest.raises(ExportError, match='nonfinite fixture'):
        export_native_adapter(trainer.model, tmp_path / 'nan', **dict(options, fixtures={'sample': sample}))
    layer = trainer.forward.sites[trainer.updates[0][0]['site_layer']]
    with trainer.forward.perturbed(trainer.nl_in['sample'], trainer.records['sample']['payload']['support'],
                                  trainer.updates[0][0], arm=trainer.arm, eta=trainer.eta):
        with pytest.raises(ExportError, match='forward override'):
            export_native_adapter(trainer.model, tmp_path / 'active', **options)
    assert 'forward' not in vars(layer)
    assert not (tmp_path / 'active').exists()


def test_frozen_floor_stops_and_nonfinite_adapter(setup, tmp_path, monkeypatch):
    import grounded_norm_sft.interventions.exporting as exporting
    base_dir = tmp_path / 'base'
    setup[0].save_pretrained(base_dir)
    trainer = fixture(setup, tmp_path / 'train')
    options = dict(base_dir=base_dir, processor=SyntheticProcessorAssets(), fixture_only=True,
                   fixtures=dict(trainer.nl_in),
                   identity={k: 'synthetic' for k in ('protocol', 'model', 'processor', 'template')})
    trainer.model.train()
    trainer.model.get_base_model().model.visual.eval()
    modes = [m.training for m in trainer.model.modules()]
    def high_floor(*args):
        args[1].eval()
        return 1.01e-4, []
    monkeypatch.setattr(exporting, 'native_repeat_floor', high_floor)
    with pytest.raises(ExportError, match='numerical/backend'):
        export_native_adapter(trainer.model, tmp_path / 'floor', **options)
    assert not (tmp_path / 'floor').exists()
    assert modes == [m.training for m in trainer.model.modules()]
    with torch.no_grad():
        trainer.named_params[0][1].flatten()[0] = float('nan')
    with pytest.raises(ExportError, match='nonfinite adapter'):
        export_native_adapter(trainer.model, tmp_path / 'adapter_nan', **options)


def test_exclusive_gpu_checks_parameters_and_buffers_without_gpu():
    from types import SimpleNamespace
    from grounded_norm_sft.interventions.exporting import _relocate_source
    class Source:
        def parameters(self):
            return iter([SimpleNamespace(device=torch.device('cpu'))])
        def buffers(self):
            return iter([SimpleNamespace(device=torch.device('cuda:0'))])
    with pytest.raises(ExportError, match='parameters/buffers off CUDA'):
        _relocate_source(Source(), None, exclusive_gpu=True)
    def fail(model):
        raise RuntimeError('relocation failed')
    with pytest.raises(RuntimeError, match='relocation failed'):
        _relocate_source(Source(), fail, exclusive_gpu=True)


def test_production_processor_requires_matching_original_bytes(setup, tmp_path):
    from grounded_norm_sft.runtime.pins import PROCESSOR_FILES, processor_assets_digest
    base_dir = tmp_path / 'base'
    setup[0].save_pretrained(base_dir)
    trainer = fixture(setup, tmp_path / 'train')
    assets = tmp_path / 'processor'
    assets.mkdir()
    for name in PROCESSOR_FILES:
        (assets / name).write_text('synthetic original bytes: ' + name)
    options = dict(base_dir=base_dir, processor=SyntheticProcessorAssets(),
                   fixtures=dict(trainer.nl_in), processor_dir=assets,
                   identity={k: 'synthetic' for k in ('protocol', 'model', 'processor', 'template')})
    with pytest.raises(ExportError, match='processor digest differs'):
        export_native_adapter(trainer.model, tmp_path / 'mismatch', **options)
    options['identity']['processor'] = processor_assets_digest(assets)[0]
    events = []
    def stop_after_copy(model):
        assert processor_assets_digest(tmp_path / 'copied') == processor_assets_digest(assets)
        events.append('verified_copy')
        raise RuntimeError('stop before child')
    modes = [m.training for m in trainer.model.modules()]
    with pytest.raises(RuntimeError, match='stop before child'):
        export_native_adapter(trainer.model, tmp_path / 'copied', source_relocator=stop_after_copy, **options)
    assert events == ['verified_copy']
    assert modes == [m.training for m in trainer.model.modules()]


def test_fresh_child_preserves_fp32_lora_on_bf16_base(setup, tmp_path):
    import subprocess
    import sys
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from grounded_norm_sft.interventions.exporting import _CHILD
    from grounded_norm_sft.runtime.export import assert_adapter_equal

    base = deepcopy(setup[0]).to(torch.bfloat16)
    base_dir = tmp_path / 'bf16_base'
    base.save_pretrained(base_dir)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=['out_proj']),
                           autocast_adapter_dtype=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_' in name:
                # Values deliberately not representable in BF16 expose a load-then-promote fix.
                parameter.copy_(torch.linspace(.10001, .29999, parameter.numel()).reshape(parameter.shape))
    saved = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    assert saved and all(t.dtype == torch.float32 for t in saved.values())
    assert any(not torch.equal(t, t.bfloat16().float()) for t in saved.values())
    assert next(model.get_base_model().parameters()).dtype == torch.bfloat16
    adapter_dir = tmp_path / 'adapter'
    model.save_pretrained(adapter_dir)
    request, result = tmp_path / 'request.pt', tmp_path / 'result.pt'
    torch.save(dict(base=str(base_dir), adapter=str(adapter_dir), dtype='bfloat16',
                    source_dtype='torch.bfloat16', device='cpu', fixtures={}), request)
    child = subprocess.run([sys.executable, '-I', '-c', _CHILD, str(request), str(result)],
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stderr
    reloaded = torch.load(result, weights_only=True)
    assert reloaded['pid'] != __import__('os').getpid()
    assert reloaded['project_imports'] == []
    assert assert_adapter_equal(saved, reloaded['adapter'])['bitwise_equal']
