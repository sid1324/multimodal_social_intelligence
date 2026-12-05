"""CPU preseal timing, refusal, dispatch and incomplete-window contracts."""
import json
from pathlib import Path
import pytest
from grounded_norm_sft.interventions.__main__ import main
from grounded_norm_sft.interventions.pipeline import Budget, BudgetExpired
from grounded_norm_sft.interventions.profiling import measure_updates
from test_interventions_cli import old_launch


def test_old_envelope_refuses_preseal_before_load(monkeypatch, tmp_path, capsys):
    from grounded_norm_sft.runtime import model
    def forbidden(*args, **kwargs):
        raise AssertionError('must refuse before device/weights')
    monkeypatch.setattr(model, 'check_device', forbidden)
    monkeypatch.setattr(model, 'load_model', forbidden)
    launch = old_launch(tmp_path)
    launch['phase'] = 'hybrid_profile_preseal'
    path = tmp_path/'launch.json'; path.write_text(json.dumps(launch))
    assert main(['profile-preseal', '--launch', str(path)]) == 2
    assert 'does not explicitly authorize hybrid_profile_preseal' in capsys.readouterr().err


def test_positive_cli_phase_dispatch(monkeypatch, capsys):
    from grounded_norm_sft.interventions import pipeline
    seen = []
    def execute(path, command, **kwargs):
        seen.append((path, command, kwargs))
        return dict(status='COMPLETE', intervention_training_allowed=False)
    monkeypatch.setattr(pipeline, 'execute', execute)
    assert main(['profile-preseal', '--launch', 'explicit.json']) == 0
    assert seen == [('explicit.json', 'profile-preseal', dict(resume=False))]
    assert json.loads(capsys.readouterr().out)['intervention_training_allowed'] is False


def test_real_cpu_native_complete_update_and_fresh_initialization(tmp_path):
    from grounded_norm_sft.interventions.profiling import run_fixture
    result = run_fixture(tmp_path)
    assert result['fresh_initialization_verified']
    for row in result['measurements']:
        assert row['status'] == 'COMPLETE' and row['completed_updates'] == row['requested_complete_updates'] == 1
        assert row['updates'][0]['window_size'] == 1
        assert row['cold_update_seconds'] > 0 and row['max_complete_update_seconds'] > 0
        assert row['peak_allocated_bytes'] is None and row['peak_memory_status'] == 'UNAVAILABLE_CPU'
    assert not list(tmp_path.rglob('adapter*')) and not list(tmp_path.rglob('selection.json'))


def test_budget_stop_discards_unfinished_window(tmp_path):
    from grounded_norm_sft.interventions.fixture import training_fixture
    model, trainer, _, _ = training_fixture(tmp_path, epochs=3)
    class StopDuringUpdate:
        calls = 0
        def check(self):
            self.calls += 1
            if self.calls >= 3:
                raise BudgetExpired('fixture cap during forward')
    result = measure_updates(model, trainer, requested=2, budget=StopDuringUpdate())
    assert result['status'] == 'INCOMPLETE' and result['completed_updates'] == 0
    assert result['requested_complete_updates'] == 2 and not result['updates']
    assert all(p.grad is None for p in trainer.params)
    assert trainer.scheduler.last_epoch == 0


def test_disposable_checkpoint_io_measured_and_removed(tmp_path):
    from grounded_norm_sft.interventions.fixture import training_fixture
    from grounded_norm_sft.interventions.profiling import measure_checkpoint_io
    model, trainer, _, budget = training_fixture(tmp_path/'setup', epochs=3)
    result = measure_updates(model, trainer, requested=1, budget=budget)
    assert result['completed_updates'] == 1
    receipt = measure_checkpoint_io(trainer, 1, tmp_path/'io', budget)
    assert receipt['seconds'] > 0 and receipt['bytes'] > 0
    assert receipt['retained_artifact'] is False and not list((tmp_path/'io').iterdir())


def test_input_only_overheads_actual_native_c2_and_modes(tmp_path):
    from grounded_norm_sft.interventions.fixture import training_fixture
    from grounded_norm_sft.interventions.profiling import measure_overheads
    model, trainer, dev, budget = training_fixture(tmp_path, epochs=3)
    model.train()
    modes = [m.training for m in model.modules()]
    result = measure_overheads(model, dev.inputs, dev.paths, dev.assignments,
        pins=dev.pins, alignment_ids=dev.alignment, seed=17, operator=dev.operator,
        arm='H-T', budget=budget, checkpoint=trainer.identity['adapter_init'])
    assert result['native_dev_seconds'] > 0 and result['c2_seconds'] > 0
    assert result['no_vote_join'] and result['dev_count'] == 64
    assert result['c2_perturbed_forwards'] == 64 and result['c2_floor_forwards'] == 80
    assert [m.training for m in model.modules()] == modes


def test_requested_count_records_all_complete_windows(tmp_path):
    from grounded_norm_sft.interventions.fixture import training_fixture
    model, trainer, _, budget = training_fixture(tmp_path, epochs=3)
    result = measure_updates(model, trainer, requested=2, budget=budget)
    assert result['completed_updates'] == result['requested_complete_updates'] == 2
    assert len(result['updates']) == 2 and len(result['warm_update_seconds']) == 1
    assert result['max_complete_update_seconds'] == max(r['seconds'] for r in result['updates'])


def test_overhead_budget_exception_restores_module_modes(tmp_path):
    from grounded_norm_sft.interventions.fixture import training_fixture
    from grounded_norm_sft.interventions.profiling import measure_overheads
    model, trainer, dev, _ = training_fixture(tmp_path, epochs=3)
    model.train(); modes = [m.training for m in model.modules()]
    with pytest.raises(BudgetExpired):
        measure_overheads(model, dev.inputs, dev.paths, dev.assignments, pins=dev.pins,
            alignment_ids=dev.alignment, seed=17, operator=dev.operator, arm='H-T',
            budget=Budget(0, 1), checkpoint=trainer.identity['adapter_init'])
    assert [m.training for m in model.modules()] == modes
