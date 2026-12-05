"""CPU refusal, native fixture and index integrity for the isolated command."""
import json
from pathlib import Path
import pytest
from grounded_norm_sft.interventions.__main__ import main
from grounded_norm_sft.interventions.gates import check_launch
from grounded_norm_sft.runtime.errors import GateError
from grounded_norm_sft.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def old_launch(tmp_path):
    launch = json.loads((ROOT / 'configs/b1_train_sealed_v1.template.json').read_text())
    launch['schema'] = 'gn_hybrid_launch_v1'
    launch['phase'] = 'hybrid_cache'
    envelope = json.loads((ROOT / 'configs/compute_approval_60su_v1.template.json').read_text())
    envelope['source_approval'] = dict(path=str(ROOT / 'provenance/USER_COMPUTE_APPROVAL_20261022.txt'),
        sha256=sha256_file(ROOT / 'provenance/USER_COMPUTE_APPROVAL_20261022.txt'))
    envelope['ledger_path'] = str(tmp_path / 'ledger-never-written.jsonl')
    approval_path = tmp_path / 'old-envelope-fixture.json'
    approval_path.write_text(json.dumps(envelope))
    launch['authorization']['approval_path'] = str(approval_path)
    launch['authorization']['approval_sha256'] = sha256_file(launch['authorization']['approval_path'])
    return launch



def linked_approval_fixture(tmp_path, phases, total_su=2):
    """Temporary explicit test-only amendment; no real approval is authored."""
    from grounded_norm_sft.runtime import ledger
    from grounded_norm_sft.interventions import approval as hybrid_approval, gates
    prior = json.loads((ROOT/'configs/compute_approval_60su_v1.template.json').read_text())
    prior['source_approval'] = dict(path=str(ROOT/'provenance/USER_COMPUTE_APPROVAL_20261022.txt'),
        sha256=sha256_file(ROOT/'provenance/USER_COMPUTE_APPROVAL_20261022.txt'))
    prior['ledger_path'] = str(tmp_path/'fixture-prior-ledger.jsonl')
    Path(prior['ledger_path']).write_text('')
    prior_path = tmp_path/'fixture-prior-approval.json'
    prior_path.write_text(json.dumps(prior))
    prior_sha = sha256_file(prior_path)
    child = dict(prior, approval_id='CPU_FIXTURE_ONLY_NOT_APPROVAL', total_su=total_su,
        phases=phases, ledger_path=str(tmp_path/'synthetic-ledger.jsonl'),
        prior_approval=dict(path=str(prior_path),sha256=prior_sha,ledger_sha256=sha256_file(prior['ledger_path'])))
    registry = tmp_path/'fixture-retirement-registry.json'
    registry.write_text(json.dumps(dict(schema='gn_hybrid_retirement_registry_v1', approved=True,
        approved_by='test-operator', approved_at='fixture', quote='TEST ONLY complete retirement registry',
        prior_approval=child['prior_approval'], retired_predecessors=[])))
    child['retired_predecessors'] = []
    child['retirement_registry'] = dict(path=str(registry), sha256=sha256_file(registry))
    scope_path=tmp_path/'fixture-explicit-scope.json'
    scope_path.write_text(json.dumps(dict(schema='gn_hybrid_scope_approval_v1', approved=True,
        approved_by='user', approval_id=child['approval_id'], prior_approval_sha256=prior_sha,
        phases=list(phases), total_su=total_su, approved_at='fixture', quote='TEST ONLY hybrid scope consent',
        retirement_registry_sha256=sha256_file(registry))))
    child['scope_approval']=dict(path=str(scope_path),sha256=sha256_file(scope_path))
    path=tmp_path/'synthetic-approval.json';path.write_text(json.dumps(child))
    sha=sha256_file(path)
    return hybrid_approval.load_approval(path,sha,ledger_phases()+gates.PHASES,60), path, sha


def ledger_phases():
    from grounded_norm_sft.runtime.gates import PHASES
    return PHASES

def test_old_envelope_refuses_without_loading(monkeypatch, tmp_path, capsys):
    import grounded_norm_sft.runtime.model as model
    def forbidden(*args, **kwargs):
        raise AssertionError('must refuse before device/load')
    for name in ('check_device', 'load_processor', 'load_model'):
        monkeypatch.setattr(model, name, forbidden)
    launch = old_launch(tmp_path)
    path = tmp_path / 'launch.json'
    path.write_text(json.dumps(launch))
    assert main(['cache', '--launch', str(path)]) == 2
    assert 'does not explicitly authorize hybrid_cache' in capsys.readouterr().err


@pytest.mark.parametrize('minutes', [True, float('nan'), float('inf'), 0, -1])
def test_nonfinite_or_wrong_slurm_refused(minutes, tmp_path):
    launch = old_launch(tmp_path)
    launch['job']['time_limit_minutes'] = minutes
    with pytest.raises(GateError) as error:
        check_launch(launch, 'hybrid_cache', env={'SLURM_JOB_ACCOUNT': 'wrong', 'SLURM_GPUS_ON_NODE': '2'})
    assert 'time_limit_minutes' in str(error.value)
    assert 'environment' in str(error.value)


def test_help_and_unsupported(capsys):
    with pytest.raises(SystemExit) as error:
        main(['--help'])
    assert error.value.code == 0
    assert 'tiny-fixture' in capsys.readouterr().out
    with pytest.raises(SystemExit) as missing:
        main(['train'])
    assert missing.value.code == 2
    assert '--launch' in capsys.readouterr().err
    with pytest.raises(SystemExit) as missing_export:
        main(['export'])
    assert missing_export.value.code == 2
    assert '--launch' in capsys.readouterr().err


def test_native_fixture_cache_resume_and_corrupt_index(tmp_path):
    from grounded_norm_sft.interventions.fixture import run
    result = run(tmp_path)
    assert result['cache_resume_verified'] and result['native_cache_complete']
    assert result['cohort_status'] == 'DEFER'
    assert result['intervention_training_allowed'] is False
    index = Path(result['index'])
    state = json.loads(index.read_text())
    assert set(state['entries']['sample']) == {'action', 'generic'}
    state['complete'] = False
    index.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match='hash mismatch'):
        run(tmp_path)


def test_budget_stop_leaves_incomplete_progress(tmp_path):
    from grounded_norm_sft.interventions.fixture import build
    from grounded_norm_sft.interventions.pipeline import cache_inputs, Budget, BudgetExpired
    model, serializer, item, alignment, image = build()
    class Inputs(dict):
        identity = dict(fixture=True)
        image_sha256 = {'sample': 'b'*64}
    with pytest.raises(BudgetExpired):
        cache_inputs(model, serializer, Inputs(sample=item), tmp_path,
            pins={k:'a'*64 for k in ('model_sha256','processor_sha256','template_sha256')},
            alignment_ids=alignment, image_for=lambda key:(image, 'image'), budget=Budget(0, 1))
    assert not list(tmp_path.glob('index*'))
    assert json.loads(next(tmp_path.glob('progress*.json')).read_text())['complete'] is False


@pytest.mark.parametrize('phase', ['hybrid_cache', 'hybrid_potency'])
def test_positive_dispatch_and_wrong_cache_before_model(monkeypatch, tmp_path, phase):
    """Synthetic test authority/reservation only; no real authorization is authored."""
    from grounded_norm_sft.runtime import ledger, gates as baseline, model as runtime_model, data_io
    from grounded_norm_sft.interventions import gates, data, pipeline, fixture
    from grounded_norm_sft.io_utils import write_once_json
    from grounded_norm_sft.data import eval_manifests
    launch = old_launch(tmp_path)
    approval, approval_path, sha = linked_approval_fixture(tmp_path,
        {phase: dict(max_su=2, max_wall_minutes=60)})
    reservation = ledger.reserve(approval, sha, phase, 10)
    launch.update(phase=phase, split='dev')
    launch['job'].update(time_limit_minutes=10, stop_margin_minutes=1, item_reserve_seconds=2)
    launch['authorization'].update(approval_path=str(approval_path), approval_sha256=sha,
        reservation_id=reservation['reservation_id'], source_snapshot_sha256='a'*64, source_manifest_sha256='b'*64)
    launch['paths']['code_root'] = str(ROOT)
    plan = ROOT / 'provenance/hybrid_norm_sft_plan_FINAL_v1.2.md'
    launch['operator_plan'] = dict(path=str(plan), sha256=sha256_file(plan))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('[]')
    launch['data'].update(normlens_manifest=str(manifest), normlens_manifest_sha256=sha256_file(manifest),
        normlens_image_dir=str(tmp_path))
    _, pin_sha = gates.load_pins()
    seal = tmp_path / 'seal.txt'
    seal.write_text(sha256_file(manifest) + '\n' + pin_sha)
    launch['seal_a'] = dict(path=str(seal), sha256=sha256_file(seal))
    monkeypatch.setattr(gates, 'verify_source_snapshot', lambda *a: 'a'*64)
    file_check = baseline._check_file_hash
    monkeypatch.setattr(baseline, '_check_file_hash', lambda c, gate, *a: None if gate == 'source snapshot' else file_check(c, gate, *a))
    for key, value in dict(SLURM_JOB_ID='123', SLURM_JOB_ACCOUNT='cis260338p',
        SLURM_JOB_PARTITION='GPU-shared', SLURM_GPUS_ON_NODE='1').items():
        monkeypatch.setenv(key, value)
    model, serializer, item, alignment, image = fixture.build()
    monkeypatch.setattr(runtime_model, 'check_device', lambda: {})
    monkeypatch.setattr(runtime_model, 'set_determinism', lambda: {})
    monkeypatch.setattr(runtime_model, 'prepare_process_env', lambda: {})
    monkeypatch.setattr(runtime_model, 'load_processor', lambda *a, **kw: (serializer.processor, {}))
    class Inputs(dict):
        _identity = {}
        image_sha256 = {'sample':'b'*64}
        @property
        def identity(self):
            return dict(self._identity)
    monkeypatch.setattr(data, 'ManifestInputs', lambda *a, **kw: Inputs(sample=item))
    class ReachedModelLoader(Exception):
        pass
    def loader(*a, **kw):
        raise ReachedModelLoader
    monkeypatch.setattr(runtime_model, 'load_model', loader)
    if phase == 'hybrid_potency':
        # This dispatch harness has synthetic releases; strict acquisition source
        # compatibility and original cache-byte pins have separate real-release tests.
        from grounded_norm_sft.interventions import acquisition_source
        monkeypatch.setattr(acquisition_source, 'verify_launch_acquisition',
            lambda launch: dict(source_snapshot_sha256='a'*64, source_manifest_sha256='b'*64))
        mapping = tmp_path / 'shuffle.json'
        write_once_json(mapping, {'sample':dict(image='x',rgb_sha256='b'*64)})
        bad_index = tmp_path / 'bad-index.json'
        write_once_json(bad_index, dict(complete=True, identity={}, entries={}))
        launch.update(shuffle_map=str(mapping), shuffle_map_sha256=sha256_file(mapping),
            cache_index=str(bad_index), cache_index_sha256=sha256_file(bad_index))
        monkeypatch.setattr(data_io, 'load_normlens', lambda *a: [])
        monkeypatch.setattr(eval_manifests, 'shuffle_maps', lambda *a: {'dev':{'mapping':json.loads(mapping.read_text())}})
    launch_path = tmp_path / 'launch.json'
    launch_path.write_text(json.dumps(launch))
    if phase == 'hybrid_cache':
        with pytest.raises(ReachedModelLoader):
            pipeline.execute(str(launch_path), 'cache')
    else:
        with pytest.raises(ValueError, match='cache/source/policy/coverage'):
            pipeline.execute(str(launch_path), 'potency')
    events = ledger.read_events(approval['ledger_path'])
    assert [e['event'] for e in events] == ['reserve', 'start']


def test_frozen_donor_raw_source_pins(tmp_path):
    from grounded_norm_sft.interventions.pipeline import donor_source_pins
    image = tmp_path / 'donor.png'
    image.write_bytes(b'fixture raw bytes; decoding checked by ImageLoader')
    raw = sha256_file(image)
    donor = dict(image='donor.png', rgb_sha256='b'*64)
    rows = [dict(**donor, image_file_sha256s=[raw])]
    source = donor_source_pins({'sample':donor}, rows, tmp_path)['sample']
    assert source == dict(**donor, path=str(image.resolve()), raw_sha256=raw)
    image.write_bytes(b'changed')
    with pytest.raises(ValueError, match='donor raw image hash'):
        donor_source_pins({'sample':donor}, rows, tmp_path)


@pytest.mark.parametrize('command', ['train','c2'])
def test_old_envelope_refuses_hybrid_train_c2_before_model(monkeypatch,tmp_path,capsys,command):
    import grounded_norm_sft.runtime.model as model
    def forbidden(*args,**kwargs):
        raise AssertionError('unauthorized launch reached device/model')
    monkeypatch.setattr(model,'check_device',forbidden)
    monkeypatch.setattr(model,'load_model',forbidden)
    launch = old_launch(tmp_path)
    launch['phase'] = 'hybrid_'+command
    path = tmp_path/'hybrid-launch.json'; path.write_text(json.dumps(launch))
    assert main([command,'--launch',str(path)])==2
    assert 'does not explicitly authorize hybrid_'+command in capsys.readouterr().err
    assert not Path(json.loads(Path(launch['authorization']['approval_path']).read_text())['ledger_path']).exists()


@pytest.mark.parametrize('command',['train','c2'])
def test_execute_reaches_authorized_training_dispatch(monkeypatch,tmp_path,command):
    """Dispatch-only seams; production gates are separately refusal tested above."""
    from grounded_norm_sft.interventions import pipeline,gates,data,fixture,training
    from grounded_norm_sft.runtime import gates as baseline,ledger,model as runtime_model
    launch = old_launch(tmp_path)
    launch.update(phase='hybrid_'+command,split='train')
    approval, approval_path, sha = linked_approval_fixture(tmp_path,
        {'hybrid_'+command: dict(max_su=2, max_wall_minutes=60)})
    launch['authorization'].update(approval_path=str(approval_path), approval_sha256=sha)
    launch['job'].update(time_limit_minutes=10,stop_margin_minutes=1,item_reserve_seconds=1)
    launch['paths']['output_root']=str(tmp_path/'out')
    launch['authorization'].update(source_snapshot_sha256='a'*64,source_manifest_sha256='b'*64)
    launch['operator_plan']=dict(sha256='c'*64)
    model,serializer,item,alignment,image=fixture.build()
    pins=gates.load_pins()[0]
    monkeypatch.setattr(baseline,'load_launch',lambda path:(launch,'a'*64))
    monkeypatch.setattr(gates,'check_launch',lambda *a,**kw:({'pins_sha256':'a'*64},approval,pins))
    monkeypatch.setattr(ledger,'mark_started',lambda *a,**kw:None)
    for name in ('prepare_process_env','check_device','set_determinism'):
        monkeypatch.setattr(runtime_model,name,lambda:None)
    monkeypatch.setattr(runtime_model,'load_processor',lambda *a,**kw:(serializer.processor,{}))
    monkeypatch.setattr(runtime_model,'load_model',lambda *a,**kw:(model,{}))
    class Inputs(dict):
        _identity={}
    monkeypatch.setattr(data,'ManifestInputs',lambda *a,**kw:Inputs(sample=item))
    monkeypatch.setenv('SLURM_JOB_ID','CPU_DISPATCH_FIXTURE')
    def dispatched(m,s,l,inputs,**kwargs):
        assert m is model and l is launch and kwargs['resume'] is True
        assert kwargs['c2_only'] is (command=='c2')
        assert 'launch_provenance' in inputs._identity
        return {'dispatch_only_fixture':command,'production_authority':False}
    monkeypatch.setattr(training,'execute_loaded',dispatched)
    assert pipeline.execute('fixture',command,resume=True)['dispatch_only_fixture']==command
    assert not model._forward_pre_hooks


def test_old_envelope_cannot_authorize_export(monkeypatch,tmp_path,capsys):
    import grounded_norm_sft.runtime.model as model
    def forbidden(*args,**kwargs):
        raise AssertionError('export must refuse before device/model')
    monkeypatch.setattr(model,'load_model',forbidden)
    launch=old_launch(tmp_path);launch['phase']='hybrid_export'
    path=tmp_path/'export-launch.json';path.write_text(json.dumps(launch))
    assert main(['export','--launch',str(path)])==2
    assert 'does not explicitly authorize hybrid_export' in capsys.readouterr().err
