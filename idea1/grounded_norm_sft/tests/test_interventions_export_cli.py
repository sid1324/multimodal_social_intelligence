"""Actual completed tiny run feeds selected export; production dispatch stays gated."""
import json
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from grounded_norm_sft.interventions import export_pipeline
from grounded_norm_sft.interventions.fixture import training_fixture
from grounded_norm_sft.interventions.training import train_model
from grounded_norm_sft.interventions.pipeline import Budget, BudgetExpired
from grounded_norm_sft.interventions.export_fixture import SyntheticProcessorAssets
from grounded_norm_sft.io_utils import read_json, ImmutableArtifactError


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp('selected-export')
    model, trainer, dev, budget = training_fixture(root, epochs=2)
    first = train_model(model, trainer, dev, root/'run', budget=budget,
        max_updates=1, update_reserve_s=.01, dev_reserve_s=.01)
    assert first['status'] == 'paused'
    model, trainer, dev, budget = training_fixture(root, epochs=2)
    second = train_model(model, trainer, dev, root/'run', budget=budget,
        resume=True, update_reserve_s=.01, dev_reserve_s=.01)
    assert second['status'] == 'complete' and second['c2']['status'] != 'UNAVAILABLE'
    return root, model, trainer, budget


def test_selected_production_dispatch_preserves_real_checkpoint(completed, monkeypatch):
    root, model, trainer, budget = completed
    selected = read_json(root/'run'/'selection.json', verify=True)
    observed = {}
    def export_seam(source, destination, **kw):
        # Only external native-export proof is intercepted; selection, manifests,
        # adapter bytes, training, fresh resume, dev and C2 are real in this test.
        from grounded_norm_sft.runtime.tensorio import load_tensors
        tensors, _ = load_tensors(Path(selected['checkpoint']['dir'])/'adapter.safetensors')
        assert all(torch.equal(p.cpu(), tensors[n]) for n,p in source.named_parameters() if p.requires_grad)
        assert not trainer.optimizer.state
        observed.update(kw)
        return dict(passed=True)
    monkeypatch.setattr('grounded_norm_sft.interventions.exporting.export_native_adapter', export_seam)
    result = export_pipeline.export_selected(model, trainer, root/'run', processor=SyntheticProcessorAssets(),
        fixtures=dict(trainer.nl_in), base_dir=root/'base', processor_dir=root/'pinned-processor',
        destination=root/'production-dispatch', identity={k:'bound-'+k for k in ('protocol','model','processor','template')},
        budget=budget, timeout=30, fixture_only=False, child_device='cuda:0')
    assert result['production_mode'] and not result['production_authorized'] and not result['fixture_mode']
    assert observed['fixture_only'] is False and observed['processor_dir'] == root/'pinned-processor'
    assert observed['child_device'] == 'cuda:0' and observed['base_dtype'] == 'bfloat16'
    assert observed['identity']['checkpoint_sha256'] == selected['checkpoint']['manifest_sha256']
    assert observed['identity']['schedule_sha256'] == trainer.identity['schedule_sha256']


def test_missing_selected_checkpoint_and_budget_stop(completed, tmp_path):
    root, model, trainer, budget = completed
    with pytest.raises(ImmutableArtifactError, match='missing SHA256 sidecar'):
        export_pipeline.selected_adapter(model, trainer, tmp_path, budget)
    expired = Budget(1, .1); expired.deadline = 0
    with pytest.raises(BudgetExpired):
        export_pipeline.selected_adapter(model, trainer, root/'run', expired)


def test_export_cli_requires_launch_and_fixture_explicit_mode():
    from grounded_norm_sft.interventions.__main__ import main
    with pytest.raises(SystemExit) as exc:
        main(['export'])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        main(['tiny-export-fixture', '--output', '/not-executed'])


def test_child_timeout_is_incomplete_without_second_child(tmp_path, monkeypatch):
    from grounded_norm_sft.interventions import exporting
    from grounded_norm_sft.interventions.fixture import build
    from grounded_norm_sft.runtime.lora import apply_lora, expected_counts
    base, serializer, item, _, _ = build()
    base.save_pretrained(tmp_path/'base')
    model, _ = apply_lora(base,17,expected_total=expected_counts(base.config.text_config.to_dict())['total'])
    calls = []
    def timeout(*args, **kwargs):
        calls.append(kwargs['timeout'])
        raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])
    monkeypatch.setattr(exporting.subprocess,'run',timeout)
    with pytest.raises(BudgetExpired, match='child timeout'):
        exporting.export_native_adapter(model,tmp_path/'export',base_dir=tmp_path/'base',
            processor=SyntheticProcessorAssets(),fixtures={item.example_id:item}, fixture_only=True,
            identity={k:'tiny-fixture' for k in ('protocol','model','processor','template')}, timeout=10,
            deadline=__import__('time').monotonic()+60)
    assert len(calls)==1 and 0 < calls[0] <= 10
    assert not (tmp_path/'export'/'export_report.json').exists()
