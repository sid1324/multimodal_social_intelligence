"""CPU launcher integration with temporary approval/source; no jobs or model assets.

The gate harness omits scientific asset fixtures, while exercising real resource,
source, approval and reservation checks. Production render calls the full hybrid gate.
"""
import json
from pathlib import Path

import pytest

from grounded_norm_sft.constants import ALLOCATION, REMOTE_ROOT
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.interventions import launch
from grounded_norm_sft.runtime import gates, ledger, source_snapshot
from grounded_norm_sft.runtime.errors import GateError


@pytest.fixture
def operational(tmp_path, monkeypatch):
    receipt = tmp_path / 'fake-consent.txt'
    receipt.write_text(ledger.USER_APPROVAL_QUOTE + '\n' + ledger.USER_APPROVAL_CAP_LINE)
    approval = dict(schema=ledger.APPROVAL_SCHEMA_V2, approval_id='temporary-test-only',
        approved_by='fixture', approved_at='2026-10-23', ledger_path=str(tmp_path / 'ledger.jsonl'),
        account=ALLOCATION, partition=ledger.PARTITION, gres=ledger.GRES, remote_root=REMOTE_ROOT,
        total_su=1, su_per_gpu_hour=2, max_job_minutes=360, max_concurrent_gpus=1,
        source_approval=dict(path=str(receipt), sha256=sha256_file(receipt)),
        phases={p: dict(max_su=1, max_wall_minutes=30) for p in launch.PHASES})
    prior = dict(approval, approval_id='prior-fixture', total_su=2,
                 ledger_path=str(tmp_path/'prior-ledger.jsonl'),
                 phases={'gpu_inventory': dict(max_su=2, max_wall_minutes=60)})
    prior_path = tmp_path/'prior-approval.json'
    prior_path.write_text(json.dumps(prior))
    prior_sha = sha256_file(prior_path)
    prior_rid = ledger.reserve(prior, prior_sha, 'gpu_inventory', 30)['reservation_id']
    ledger.settle(prior, prior_sha, prior_rid, 1, 'fake prior scheduler evidence')
    approval['prior_approval'] = dict(path=str(prior_path), sha256=prior_sha,
                                     ledger_sha256=sha256_file(prior['ledger_path']))
    registry = tmp_path/'retirement-registry.json'
    registry.write_text(json.dumps(dict(schema='gn_hybrid_retirement_registry_v1', approved=True,
        approved_by='user', approved_at='fixture-date', quote='TEST FIXTURE ONLY retirement registry',
        prior_approval=approval['prior_approval'], retired_predecessors=[])))
    approval['retired_predecessors'] = []
    approval['retirement_registry'] = dict(path=str(registry), sha256=sha256_file(registry))
    scope = tmp_path/'fake-hybrid-consent.json'
    scope.write_text(json.dumps(dict(schema='gn_hybrid_scope_approval_v1', approved=True,
        approved_by='user', approval_id=approval['approval_id'], prior_approval_sha256=prior_sha,
        total_su=approval['total_su'], phases=list(approval['phases']), approved_at='fixture-date',
        retirement_registry_sha256=sha256_file(registry),
        quote='TEST FIXTURE ONLY explicit hybrid scope')))
    approval['scope_approval'] = dict(path=str(scope), sha256=sha256_file(scope))
    ap = tmp_path / 'approval.json'
    ap.write_text(json.dumps(approval))
    pins = dict(psc=dict(account=ALLOCATION, partition=ledger.PARTITION, gres=ledger.GRES,
                         remote_root=REMOTE_ROOT, approved_su_budget=None))
    monkeypatch.setattr(launch, 'load_pins', lambda: (pins, 'pins'))
    monkeypatch.setattr(source_snapshot, 'REMOTE_ROOT', str(tmp_path))
    root = tmp_path / 'releases' / ('a' * 64)
    source = root / 'src/grounded_norm_sft/interventions/__main__.py'
    source.parent.mkdir(parents=True)
    source.write_text('pass\n')
    (root / 'SOURCE_SNAPSHOT_SHA256').write_text(root.name)
    (root / 'SHA256SUMS').write_text(f'{sha256_file(source)}  src/grounded_norm_sft/interventions/__main__.py\n')
    calls = []

    def gate(template, phase, *, env=None, require_reservation=True):
        calls.append(require_reservation)
        a, sha = launch.read_approval(template['authorization']['approval_path'],
                                      template['authorization']['approval_sha256'])
        collector = gates._Collector()
        gates._job(collector, template, pins, phase)
        auth = template['authorization']
        source_snapshot.verify_source_snapshot(template['paths']['code_root'], auth['source_snapshot_sha256'])
        if require_reservation:
            collector.problems.extend(ledger.check_reservation(a, sha, auth.get('reservation_id'), phase,
                template['job']['time_limit_minutes'], auth.get('after_job')))
        if collector.problems:
            raise GateError(collector.problems)
    monkeypatch.setattr(launch, 'check_launch', gate)
    template = dict(schema='gn_hybrid_launch_v1', phase='hybrid_cache', authorization={},
        paths=dict(python='/pinned/bin/python', model_dir='/local/model', output_root=REMOTE_ROOT+'/hybrid'),
        job=dict(account=ALLOCATION, partition=ledger.PARTITION, gres=ledger.GRES, remote_root=REMOTE_ROOT,
                 time_limit_minutes=10, stop_margin_minutes=1))
    tp = tmp_path / 'template.json'
    tp.write_text(json.dumps(template))
    return tp, ap, root, calls, source


def test_render_serial_submission_accounting_and_budget(operational, tmp_path, capsys):
    template, approval, root, calls, _ = operational
    first = launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    assert calls == [False, True]
    script = Path(first['script']).read_text()
    assert 'grounded_norm_sft.interventions cache --launch' in script
    assert f'PYTHONPATH={root}/src' in script
    assert f'cd {REMOTE_ROOT}' in script
    assert first['submitted'] is False
    rid = first['reservation']['reservation_id']
    with pytest.raises(GateError, match='one GPU job at a time'):
        launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    assert launch.main(['record-submission', '--approval', str(approval), '--reservation', rid, '--job-id', '111']) == 0
    second = launch.render_job(template, tmp_path/'out', approval, after_job='111', code_root=str(root))
    assert '#SBATCH --dependency=afterany:111' in Path(second['script']).read_text()
    with pytest.raises(GateError, match='tail'):
        launch.render_job(template, tmp_path/'out', approval, after_job='111', code_root=str(root))
    rid2 = second['reservation']['reservation_id']
    assert launch.main(['record-submission', '--approval', str(approval), '--reservation', rid2, '--job-id', '222']) == 0
    third = launch.render_job(template, tmp_path/'out', approval, after_job='222', code_root=str(root))
    a, sha = launch.read_approval(approval)
    ledger.record_submission(a, sha, third['reservation']['reservation_id'], '333')
    with pytest.raises(GateError, match='exceeds envelope total'):
        launch.render_job(template, tmp_path/'out', approval, after_job='333', code_root=str(root))
    assert launch.main(['reconcile', '--approval', str(approval), '--reservation', rid, '--job-id', '111',
        '--elapsed-seconds', '300', '--alloc-gpus', '1', '--source', 'temporary sacct fixture']) == 0
    assert launch.main(['settle', '--approval', str(approval), '--reservation', rid2, '--consumed-su', '0',
        '--source', 'fixture cancelled before execution']) == 0
    assert ledger.ledger_accounting(a, sha)['committed_total'] == pytest.approx(.5)
    from grounded_norm_sft.interventions.approval import cumulative_accounting
    cumulative = cumulative_accounting(a, sha)
    assert cumulative['prior_consumed_su'] == 1
    assert cumulative['cumulative_committed_su'] == pytest.approx(1.5)
    assert cumulative['cumulative_cap_su'] == 2
    assert cumulative['cumulative_remaining_su'] == pytest.approx(.5)
    assert launch.main(['ledger-summary', '--approval', str(approval)]) == 0
    assert launch.main(['approval', '--approval', str(approval)]) == 0


def test_bad_account_source_and_phase_never_reserve(operational, tmp_path):
    template, approval, root, _, source = operational
    original = json.loads(template.read_text())
    bad = json.loads(template.read_text())
    bad['job']['account'] = 'wrong'
    template.write_text(json.dumps(bad))
    with pytest.raises(GateError, match='account'):
        launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    template.write_text(json.dumps(original))
    source.write_text('tampered\n')
    with pytest.raises(GateError, match='hash mismatch'):
        launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    original['phase'] = 'b1_train'
    template.write_text(json.dumps(original))
    with pytest.raises(GateError, match='hybrid phase'):
        launch.render_job(template, tmp_path/'out', approval)
    a, sha = launch.read_approval(approval)
    assert ledger.ledger_accounting(a, sha)['committed_total'] == 0


def test_final_failure_releases_only_unsubmitted_reservation(operational, tmp_path, monkeypatch):
    template, approval, root, _, _ = operational
    original_gate = launch.check_launch
    def fail_final(*args, **kwargs):
        original_gate(*args, **kwargs)
        if kwargs.get('require_reservation', True):
            raise GateError(['test final gate refusal'])
    monkeypatch.setattr(launch, 'check_launch', fail_final)
    with pytest.raises(GateError, match='final gate refusal'):
        launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    a, sha = launch.read_approval(approval)
    acct = ledger.ledger_accounting(a, sha)
    assert acct['committed_total'] == 0 and acct['open_reservations'] == []
    assert not list((tmp_path/'out').glob('*.sbatch'))


@pytest.mark.parametrize('phase,command', launch.PHASE_COMMAND.items())
def test_explicit_phase_command_mapping(phase, command):
    template = dict(phase=phase, authorization={}, paths=dict(python='/env/python', code_root='/release'),
        job=dict(account=ALLOCATION, partition=ledger.PARTITION, gres=ledger.GRES,
                 time_limit_minutes=10, remote_root=REMOTE_ROOT))
    assert f'grounded_norm_sft.interventions {command} --launch' in launch.render_script(template, '/launch.json')


def test_linked_prior_usage_scope_and_execution_gate_refusals(operational, tmp_path):
    from grounded_norm_sft.interventions import gates as hybrid_gates
    template, approval, root, _, _ = operational
    envelope = json.loads(approval.read_text())
    original = approval.read_text()
    envelope['total_su'] = 1.01
    approval.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='cumulative remaining'):
        launch.read_approval(approval)
    approval.write_text(original)
    envelope = json.loads(original)
    envelope['scope_approval'] = dict(path=str(tmp_path/'fake-consent.txt'),
        sha256=sha256_file(tmp_path/'fake-consent.txt'))
    approval.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='distinct explicit hybrid'):
        launch.read_approval(approval)
    approval.write_text(original)
    prior_path = tmp_path/'prior-approval.json'
    prior = json.loads(prior_path.read_text())
    prior_sha = sha256_file(prior_path)
    # A later baseline reservation invalidates the frozen linkage in render AND
    # the actual execution gate, even before model/data/source fixtures matter.
    ledger.reserve(prior, prior_sha, 'gpu_inventory', 10)
    with pytest.raises(GateError, match='prior ledger changed'):
        launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    actual = dict(phase='hybrid_cache', schema='gn_hybrid_launch_v1',
        authorization=dict(approval_path=str(approval), approval_sha256=sha256_file(approval)))
    with pytest.raises(GateError, match='prior ledger changed'):
        hybrid_gates.check_launch(actual, 'hybrid_cache')
    # Rebinding an open prior ledger hash still cannot authorize compute.
    envelope = json.loads(original)
    envelope['prior_approval']['ledger_sha256'] = sha256_file(prior['ledger_path'])
    approval.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='all prior reservations must be settled'):
        launch.read_approval(approval)


def test_amendment_hash_identity_and_start_serial_evidence(operational, tmp_path, monkeypatch):
    template, approval, root, _, _ = operational
    first = launch.render_job(template, tmp_path/'out', approval, code_root=str(root))
    a, sha = launch.read_approval(approval)
    rid = first['reservation']['reservation_id']
    ledger.record_submission(a, sha, rid, '111')
    second = launch.render_job(template, tmp_path/'out', approval, after_job='111', code_root=str(root))
    rid2 = second['reservation']['reservation_id']
    ledger.record_submission(a, sha, rid2, '222')
    from grounded_norm_sft.interventions import approval as hybrid_approval
    monkeypatch.setattr(ledger, 'predecessor_terminal', lambda job: False)
    with pytest.raises(GateError, match='not positively terminal'):
        hybrid_approval.mark_started(a, sha, rid2, 'hybrid_cache', 10, '222')
    with pytest.raises(GateError, match='match recorded submission'):
        hybrid_approval.mark_started(a, sha, rid2, 'hybrid_cache', 10, '333')
    monkeypatch.setattr(ledger, 'predecessor_terminal', lambda job: job == '111')
    hybrid_approval.mark_started(a, sha, rid2, 'hybrid_cache', 10, '222')
    changed = json.loads(approval.read_text())
    changed['approved_at'] = 'changed'
    approval.write_text(json.dumps(changed))
    with pytest.raises(GateError, match='changed under the same approval_id'):
        a2, sha2 = launch.read_approval(approval)
        ledger.ledger_accounting(a2, sha2)


def test_prior_cannot_exceed_original_60_even_without_project_pin(operational):
    _, approval, _, _, _ = operational
    envelope = json.loads(approval.read_text())
    prior_path = Path(envelope['prior_approval']['path'])
    prior = json.loads(prior_path.read_text())
    prior['total_su'] = 61
    prior_path.write_text(json.dumps(prior))
    envelope['prior_approval']['sha256'] = sha256_file(prior_path)
    approval.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='user-approved 60'):
        launch.read_approval(approval)


def test_first_gate_template_remains_unapproved(tmp_path):
    template = Path(__file__).resolve().parents[1]/'configs/hybrid_dev_cache_first_gate.template.json'
    proposal = json.loads(template.read_text())
    assert proposal['phase'] == 'hybrid_cache' and proposal['split'] == 'dev'
    assert proposal['job']['time_limit_minutes'] == 60
    assert proposal['job']['stop_margin_minutes'] == 5
    assert proposal['job']['item_reserve_seconds'] == 60
    assert all(proposal['authorization'][k] is None for k in
        ('approval_path','approval_sha256','reservation_id','source_snapshot_sha256','source_manifest_sha256'))
    with pytest.raises(GateError, match='existing explicitly approved hybrid'):
        launch.render_job(template, tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_retirement_registry_required_and_cannot_omit_known_child(operational):
    _, path, _, _, _ = operational
    envelope = json.loads(path.read_text())
    envelope.pop('retirement_registry')
    path.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='operator retirement registry required'):
        launch.read_approval(path)


def test_retired_child_accounting_corruption_and_omission(operational, tmp_path, monkeypatch):
    _, path, _, _, _ = operational
    from grounded_norm_sft.interventions import approval as hybrid
    envelope = json.loads(path.read_text())
    child = dict(envelope, approval_id='retired-cache', total_su=.5,
        ledger_path=str(tmp_path/'retired-ledger.jsonl'),
        phases={'hybrid_cache': dict(max_su=.5, max_wall_minutes=15)})
    child_path = tmp_path/'retired.json'
    child_path.write_text(json.dumps(child))
    child_sha = sha256_file(child_path)
    rid = ledger.reserve(child, child_sha, 'hybrid_cache', 10)['reservation_id']
    ledger.settle(child, child_sha, rid, .25, 'terminal test fixture')
    ref = dict(path=str(child_path), sha256=child_sha, ledger_sha256=sha256_file(child['ledger_path']))
    envelope['retired_predecessors'] = [ref]
    envelope['total_su'] = .75
    envelope['phases'] = {k: dict(max_su=.75, max_wall_minutes=20) for k in envelope['phases']}
    registry_path = Path(envelope['retirement_registry']['path'])
    registry = json.loads(registry_path.read_text())
    registry['retired_predecessors'] = [ref]
    registry_path.write_text(json.dumps(registry))
    envelope['retirement_registry']['sha256'] = sha256_file(registry_path)
    scope_path = Path(envelope['scope_approval']['path'])
    scope = json.loads(scope_path.read_text())
    scope.update(total_su=.75, retirement_registry_sha256=sha256_file(registry_path))
    scope_path.write_text(json.dumps(scope))
    envelope['scope_approval']['sha256'] = sha256_file(scope_path)
    path.write_text(json.dumps(envelope))
    a, sha = launch.read_approval(path)
    assert hybrid.cumulative_accounting(a, sha)['retired_predecessor_consumed_su'] == .25
    from contextlib import contextmanager
    lock_order = []
    real_lock = ledger._locked
    @contextmanager
    def track_lock(path):
        lock_order.append(Path(path).resolve())
        with real_lock(path):
            yield
    monkeypatch.setattr(ledger, '_locked', track_lock)
    with hybrid._ancestor_locks(a):
        pass
    assert lock_order == sorted([Path(child['ledger_path']).resolve(),
        Path(json.loads(Path(envelope['prior_approval']['path']).read_text())['ledger_path']).resolve()], key=str)
    oversized = dict(envelope, total_su=.76)
    path.write_text(json.dumps(oversized))
    with pytest.raises(GateError, match='cumulative remaining'):
        launch.read_approval(path)
    duplicate = dict(envelope, retired_predecessors=[ref, ref])
    registry['retired_predecessors'] = [ref, ref]
    registry_path.write_text(json.dumps(registry))
    duplicate['retirement_registry'] = dict(path=str(registry_path), sha256=sha256_file(registry_path))
    path.write_text(json.dumps(duplicate))
    with pytest.raises(GateError, match='distinct retired predecessor'):
        launch.read_approval(path)
    registry['retired_predecessors'] = [ref]
    registry_path.write_text(json.dumps(registry))
    for refs in ([], [ref, ref]):
        corrupted = dict(envelope, retired_predecessors=refs)
        path.write_text(json.dumps(corrupted))
        with pytest.raises(GateError, match='registry mismatch'):
            launch.read_approval(path)
    path.write_text(json.dumps(envelope))
    ledger.reserve(child, child_sha, 'hybrid_cache', 1)
    with pytest.raises(GateError, match='predecessor ledger changed'):
        launch.read_approval(path)
    ref['ledger_sha256'] = sha256_file(child['ledger_path'])
    registry['retired_predecessors'] = [ref]
    registry_path.write_text(json.dumps(registry))
    envelope['retirement_registry']['sha256'] = sha256_file(registry_path)
    path.write_text(json.dumps(envelope))
    with pytest.raises(GateError, match='zero open'):
        launch.read_approval(path)


def test_legacy_cache_envelope_is_audit_only(operational):
    from grounded_norm_sft.interventions import approval as hybrid
    _, path, _, _, _ = operational
    envelope = json.loads(path.read_text())
    envelope.pop('retirement_registry')
    envelope.pop('retired_predecessors')
    envelope['phases'] = {'hybrid_cache': envelope['phases']['hybrid_cache']}
    scope_path = Path(envelope['scope_approval']['path'])
    scope = json.loads(scope_path.read_text())
    scope['phases'] = ['hybrid_cache']
    scope_path.write_text(json.dumps(scope))
    envelope['scope_approval']['sha256'] = sha256_file(scope_path)
    path.write_text(json.dumps(envelope))
    a, sha = launch.read_approval(path)
    assert hybrid.cumulative_accounting(a, sha)['cumulative_committed_su'] == 1
    with pytest.raises(GateError, match='registry required for new execution'):
        hybrid.reserve(a, sha, 'hybrid_cache', 10)
    with pytest.raises(GateError, match='registry required for new execution'):
        hybrid.mark_started(a, sha, 'not-an-id', 'hybrid_cache', 10, '111')


def test_potency_template_is_explicitly_unapproved(tmp_path):
    template = Path(__file__).resolve().parents[1]/'configs/hybrid_dev_potency_first_gate.template.json'
    proposal = json.loads(template.read_text())
    assert proposal['_template'].startswith('UNAPPROVED')
    assert proposal['phase'] == 'hybrid_potency' and proposal['split'] == 'dev'
    assert proposal['proposed_gate']['full_forwards'] == 1104
    assert proposal['proposed_gate']['cohort_size'] == 128
    assert proposal['proposed_gate']['max_su'] == 2
    assert proposal['job']['gres'] == 'gpu:h100-80:1'
    assert proposal['job']['time_limit_minutes'] == 60
    assert all(value is None for value in proposal['authorization'].values())
    with pytest.raises(GateError, match='existing explicitly approved hybrid'):
        launch.render_job(template, tmp_path/'unapproved')
    assert not (tmp_path/'unapproved').exists()
