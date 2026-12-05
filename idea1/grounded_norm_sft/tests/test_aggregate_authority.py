"""CPU-only aggregate accounting regression fixtures; no actual project ledgers."""
import json
from pathlib import Path
import pytest
from grounded_norm_sft.constants import ALLOCATION, REMOTE_ROOT
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.runtime import ledger
from grounded_norm_sft.runtime.errors import GateError
from grounded_norm_sft.interventions import aggregate


def bind(path):
    return dict(path=str(path), sha256=sha256_file(path))


@pytest.fixture
def authority(tmp_path):
    source = tmp_path/'source.txt'
    source.write_text(ledger.USER_APPROVAL_QUOTE+'\n'+ledger.USER_APPROVAL_CAP_LINE+'\n'+
        "GPU hours, I'm giving you permission for that. Just run everything, just submit all the jobs. And if there are some problems and we need to change it, we will make the change as these tests are going on. I know this is a sequential thing, but submit everything\n"+
        'Or hundred GPU hour, I just want it to be done by tomorrow')
    old = dict(schema=ledger.APPROVAL_SCHEMA_V2, approval_id='fixture-old', approved_by='user',
        approved_at='fixture', ledger_path=str(tmp_path/'old.jsonl'), account=ALLOCATION,
        partition=ledger.PARTITION, gres=ledger.GRES, remote_root=REMOTE_ROOT, total_su=60,
        su_per_gpu_hour=2, max_job_minutes=360, max_concurrent_gpus=1,
        source_approval=bind(source), phases={'hybrid_potency':dict(max_su=60,max_wall_minutes=360)})
    old_path=tmp_path/'old.json';old_path.write_text(json.dumps(old));old_sha=sha256_file(old_path)
    r=ledger.reserve(old,old_sha,'hybrid_potency',60)
    ledger.record_submission(old,old_sha,r['reservation_id'],'123')
    ledger.mark_started(old,old_sha,r['reservation_id'],'hybrid_potency',60,'123')
    snapshot=tmp_path/'snapshot.jsonl';snapshot.write_bytes(Path(old['ledger_path']).read_bytes())
    registry=tmp_path/'registry.json';registry.write_text(json.dumps(dict(schema='gn_aggregate_predecessors_v1',
        entries=[dict(approval=bind(old_path),ledger_snapshot=bind(snapshot),status='active')])))
    scope=tmp_path/'scope.json'
    a=dict(old,schema=ledger.APPROVAL_SCHEMA_V3,approval_id='fixture-new',total_su=200,total_gpu_hours=100,
        max_concurrent_gpus=3,ledger_path=str(tmp_path/'new.jsonl'),predecessor_registry=bind(registry),
        phases={'hybrid_train':dict(max_su=200,max_wall_minutes=360)},scope_approval={})
    scope.write_text(json.dumps(dict(schema='gn_aggregate_scope_approval_v1',approved=True,approved_by='user',
        approval_id=a['approval_id'],total_gpu_hours=100,total_su=200,max_concurrent_gpus=3,
        registry_sha256=sha256_file(registry),source_approval_sha256=sha256_file(source),
        phases=list(a['phases']),quote='Or hundred GPU hour, I just want it to be done by tomorrow')))
    a['scope_approval']=bind(scope)
    ap=tmp_path/'new.json';ap.write_text(json.dumps(a));sha=sha256_file(ap)
    return ap,sha,old,old_sha,r


def test_active_prefix_can_settle_without_hash_freeze(authority):
    ap,sha,old,old_sha,r=authority
    a=aggregate.load_approval(ap,sha,('hybrid_train','hybrid_potency'))
    before = aggregate.cumulative_accounting(a,sha)
    assert before['cumulative_committed_su']==2
    assert before['cumulative_committed_gpu_hours']==1
    assert before['predecessor_committed_gpu_hours']==1
    assert before['cumulative_cap_gpu_hours']==100
    assert before['cumulative_remaining_gpu_hours']==99
    ledger.reconcile(old,old_sha,r['reservation_id'],'123',1800,1,'fixture terminal sacct')
    a=aggregate.load_approval(ap,sha,('hybrid_train','hybrid_potency'))
    after = aggregate.cumulative_accounting(a,sha)
    assert after['cumulative_committed_su']==1
    assert after['cumulative_committed_gpu_hours']==.5
    assert after['predecessor_committed_gpu_hours']==.5
    assert after['cumulative_remaining_gpu_hours']==99.5


def test_direct_primitive_reserve_includes_predecessor_and_parallel(authority):
    ap,sha,*_=authority
    a=ledger.load_approval(ap,sha,('hybrid_train',))
    for _ in range(16):
        ledger.reserve(a,sha,'hybrid_train',360)
    assert aggregate.cumulative_accounting(a,sha)['cumulative_committed_su']==194
    with pytest.raises(GateError,match='aggregate actual-plus-reserved'):
        ledger.reserve(a,sha,'hybrid_train',360)


def test_active_rewrite_and_new_old_reservation_refused(authority):
    ap,sha,old,old_sha,r=authority
    p=Path(old['ledger_path']);original=p.read_bytes();p.write_bytes(original.replace(b'123',b'124'))
    with pytest.raises(GateError,match='prefix rewritten'):
        aggregate.load_approval(ap,sha,('hybrid_train',))
    p.write_bytes(original)
    ledger.settle(old,old_sha,r['reservation_id'],1,'fixture')
    ledger.reserve(old,old_sha,'hybrid_potency',60)
    with pytest.raises(GateError,match='unauthorized reservations'):
        aggregate.load_approval(ap,sha,('hybrid_train',))


def test_runtime_lineage_concurrency_and_submission(authority,monkeypatch):
    ap,sha,*_=authority
    a=ledger.load_approval(ap,sha,('hybrid_train',))
    monkeypatch.setattr(ledger,'predecessor_terminal',lambda job:False)
    for job in ('200','201'):
        r=ledger.reserve(a,sha,'hybrid_train',10)
        ledger.record_submission(a,sha,r['reservation_id'],job)
        ledger.mark_started(a,sha,r['reservation_id'],'hybrid_train',10,job)
    r=ledger.reserve(a,sha,'hybrid_train',10)
    ledger.record_submission(a,sha,r['reservation_id'],'202')
    with pytest.raises(GateError,match='lineage GPU concurrency'):
        ledger.mark_started(a,sha,r['reservation_id'],'hybrid_train',10,'202')


def test_declared_hybrid_eval_scope_stays_unimplemented(authority, tmp_path, monkeypatch):
    from grounded_norm_sft.interventions import approval, launch, gates
    ap, _, _, _, _ = authority
    a = json.loads(ap.read_text())
    a['phases']['hybrid_eval'] = dict(max_su=200, max_wall_minutes=360)
    scope_path = Path(a['scope_approval']['path'])
    scope = json.loads(scope_path.read_text())
    scope['phases'] = list(a['phases'])
    scope_path.write_text(json.dumps(scope))
    a['scope_approval'] = bind(scope_path)
    ap.write_text(json.dumps(a))
    accepted = ledger.load_approval(ap, sha256_file(ap), approval.HYBRID_PHASES)
    assert 'hybrid_eval' in accepted['phases']
    assert 'hybrid_eval' not in launch.PHASE_COMMAND
    assert 'hybrid_eval' not in gates.PHASES
    monkeypatch.setattr(launch, 'load_launch', lambda _: ({'phase': 'hybrid_eval'}, 'fixture'))
    def forbidden_reservation(*args, **kwargs):
        pytest.fail('unsupported phase attempted a reservation')
    monkeypatch.setattr(approval, 'reserve', forbidden_reservation)
    with pytest.raises(GateError, match='explicit supported hybrid phase required'):
        launch.render_job(tmp_path/'declared.json', tmp_path/'output', ap)
    assert not Path(accepted['ledger_path']).exists()
    assert not (tmp_path/'output').exists()


@pytest.fixture
def successor(authority, tmp_path):
    ap,sha,old,old_sha,old_reservation=authority
    original=aggregate.load_approval(ap,sha,('hybrid_train','hybrid_potency'))
    active=[]
    for job in ('201','202'):
        event=ledger.reserve(original,sha,'hybrid_train',120)
        ledger.record_submission(original,sha,event['reservation_id'],job)
        ledger.mark_started(original,sha,event['reservation_id'],'hybrid_train',120,job)
        active.append((event,job))
    snapshot=tmp_path/'v3_snapshot.jsonl'
    snapshot.write_bytes(Path(original['ledger_path']).read_bytes())
    registry=json.loads(Path(original['predecessor_registry']['path']).read_text())
    registry['entries'].append(dict(approval=bind(ap),ledger_snapshot=bind(snapshot),status='active'))
    registry_path=tmp_path/'successor_registry.json'
    registry_path.write_text(json.dumps(registry))
    source=tmp_path/'successor_source.txt';source.write_text(aggregate.SUCCESSOR_QUOTE)
    scope_path=tmp_path/'successor_scope.json'
    a=dict(original,approval_id='fixture-200gpuh',total_su=400,total_gpu_hours=200,
        max_concurrent_gpus=8,ledger_path=str(tmp_path/'successor.jsonl'),
        source_approval=bind(source),predecessor_registry=bind(registry_path),
        supersedes_aggregate=bind(ap),phases={'hybrid_train':dict(max_su=400,max_wall_minutes=360)})
    a={k:v for k,v in a.items() if not k.startswith('_')}
    scope=dict(schema='gn_aggregate_scope_approval_v1',approved=True,approved_by='user',
        approval_id=a['approval_id'],total_gpu_hours=200,total_su=400,max_concurrent_gpus=8,
        registry_sha256=sha256_file(registry_path),source_approval_sha256=sha256_file(source),
        supersedes_aggregate_sha256=sha,phases=list(a['phases']),quote=aggregate.SUCCESSOR_QUOTE)
    scope_path.write_text(json.dumps(scope));a['scope_approval']=bind(scope_path)
    path=tmp_path/'successor.json';path.write_text(json.dumps(a))
    return path,ap,sha,old,old_sha,old_reservation,active


def refresh_successor(path, *, change=None):
    a=json.loads(path.read_text())
    if change is not None:
        change(a)
    a['predecessor_registry']=bind(Path(a['predecessor_registry']['path']))
    a['source_approval']=bind(Path(a['source_approval']['path']))
    sp=Path(a['scope_approval']['path']);scope=json.loads(sp.read_text())
    scope.update(registry_sha256=a['predecessor_registry']['sha256'],
                 source_approval_sha256=a['source_approval']['sha256'])
    sp.write_text(json.dumps(scope));a['scope_approval']=bind(sp)
    path.write_text(json.dumps(a))
    return sha256_file(path)


def test_successor_counts_flat_history_and_two_active_exports_once(successor):
    path,ap,old_sha,old,prior_sha,r,active=successor
    sha=sha256_file(path);a=aggregate.load_approval(path,sha,('hybrid_train',))
    report=aggregate.cumulative_accounting(a,sha)
    assert report['predecessor_committed_su']==10  # v2:2 + v3 own:4+4 (not recursive12)
    assert report['cumulative_cap_gpu_hours']==200
    assert len(aggregate.predecessors(a,a['_aggregate_phases']))==2
    original=ledger.load_approval(ap,old_sha,('hybrid_train',))
    for event,job in active:
        ledger.reconcile(original,old_sha,event['reservation_id'],job,1800,1,'terminal fixture')
    ledger.reconcile(old,prior_sha,r['reservation_id'],'123',900,1,'terminal fixture')
    assert aggregate.cumulative_accounting(a,sha)['predecessor_committed_su']==2.5
    assert ledger.load_approval(ap,old_sha,('hybrid_train',))['total_su']==200
    assert ledger.load_approval(ap,old_sha,('hybrid_train',))['max_concurrent_gpus']==3


@pytest.mark.parametrize('mutation', ['omit_v2','omit_v3','duplicate','extra'])
def test_successor_exact_ancestor_registry_coverage(successor,mutation):
    path,*_=successor
    a=json.loads(path.read_text());rp=Path(a['predecessor_registry']['path'])
    registry=json.loads(rp.read_text())
    if mutation=='omit_v2': registry['entries'].pop(0)
    elif mutation=='omit_v3': registry['entries'].pop()
    elif mutation=='duplicate': registry['entries'].append(registry['entries'][0])
    else:
        entry=dict(registry['entries'][0]);reference=dict(entry['approval'])
        extra=path.parent/'extra.json';raw=json.loads(Path(reference['path']).read_text())
        raw.update(approval_id='extra',ledger_path=str(path.parent/'extra.jsonl'))
        extra.write_text(json.dumps(raw));entry['approval']=bind(extra);registry['entries'].append(entry)
    rp.write_text(json.dumps(registry));sha=refresh_successor(path)
    with pytest.raises(GateError,match='exact original v2 history and v3 own ledger once'):
        aggregate.load_approval(path,sha,('hybrid_train',))


@pytest.mark.parametrize('mutation', ['wrong_quote','wrong_cap','wrong_concurrency','missing_predecessor','unbound_predecessor'])
def test_successor_explicit_200_authority_required(successor,mutation):
    path,ap,*_=successor
    def change(a):
        if mutation=='wrong_quote': Path(a['source_approval']['path']).write_text('Or hundred GPU hour, I just want it to be done by tomorrow')
        elif mutation=='wrong_cap': a.update(total_su=200,total_gpu_hours=100)
        elif mutation=='wrong_concurrency': a['max_concurrent_gpus']=9
        elif mutation=='missing_predecessor': del a['supersedes_aggregate']
        else: a['supersedes_aggregate']['sha256']='0'*64
    sha=refresh_successor(path,change=change)
    with pytest.raises(GateError):
        aggregate.load_approval(path,sha,('hybrid_train',))


def test_successor_reservation_cap_includes_history(successor):
    path,*_=successor;sha=sha256_file(path)
    a=aggregate.load_approval(path,sha,('hybrid_train',))
    for _ in range(32): ledger.reserve(a,sha,'hybrid_train',360)
    assert aggregate.cumulative_accounting(a,sha)['cumulative_committed_su']==394
    with pytest.raises(GateError,match='aggregate actual-plus-reserved'):
        ledger.reserve(a,sha,'hybrid_train',360)
    with pytest.raises(GateError,match='wall time'):
        ledger.reserve(a,sha,'hybrid_train',361)


def test_successor_refuses_new_superseded_reservation(successor):
    path,ap,original_sha,*_=successor;sha=sha256_file(path)
    original=ledger.load_approval(ap,original_sha,('hybrid_train',))
    ledger.reserve(original,original_sha,'hybrid_train',10)
    with pytest.raises(GateError,match='unauthorized reservations'):
        aggregate.load_approval(path,sha,('hybrid_train',))


def test_successor_runtime_counts_active_ancestor_concurrency(successor,monkeypatch):
    path,*_=successor;sha=sha256_file(path)
    a=aggregate.load_approval(path,sha,('hybrid_train',))
    monkeypatch.setattr(ledger,'predecessor_terminal',lambda job:False)
    for job in ('301','302','303','304','305'):
        r=ledger.reserve(a,sha,'hybrid_train',10)
        ledger.record_submission(a,sha,r['reservation_id'],job)
        ledger.mark_started(a,sha,r['reservation_id'],'hybrid_train',10,job)
    r=ledger.reserve(a,sha,'hybrid_train',10)
    ledger.record_submission(a,sha,r['reservation_id'],'306')
    with pytest.raises(GateError,match='lineage GPU concurrency'):
        ledger.mark_started(a,sha,r['reservation_id'],'hybrid_train',10,'306')


def test_successor_uses_stable_locks_for_all_ledgers(successor,monkeypatch):
    from contextlib import contextmanager
    path,*_=successor;sha=sha256_file(path)
    a=aggregate.load_approval(path,sha,('hybrid_train',));taken=[]
    @contextmanager
    def record(path):
        taken.append(Path(path).resolve());yield
    monkeypatch.setattr(ledger,'_locked',record)
    with aggregate.locked(a): pass
    assert len(taken)==3 and taken==sorted(set(taken),key=str)


def test_successor_pending_ancestor_can_submit_start_without_extra_slots(successor,monkeypatch):
    path,ap,original_sha,old,old_sha,old_reservation,active=successor
    event,job=active[-1];rid=event['reservation_id']
    original=ledger.load_approval(ap,original_sha,('hybrid_train',))
    lp=Path(original['ledger_path'])
    events=ledger.read_events(lp)
    prefix=[row for row in events if not (row['reservation_id']==rid and row['event'] in ('start','submission'))]
    raw=''.join(json.dumps(row)+'\n' for row in prefix).encode()
    lp.write_bytes(raw)
    a=json.loads(path.read_text());rp=Path(a['predecessor_registry']['path'])
    registry=json.loads(rp.read_text());entry=registry['entries'][-1]
    snapshot=Path(entry['ledger_snapshot']['path']);snapshot.write_bytes(raw)
    entry['ledger_snapshot']=bind(snapshot);rp.write_text(json.dumps(registry))
    sha=refresh_successor(path);a=aggregate.load_approval(path,sha,('hybrid_train',))
    monkeypatch.setattr(ledger,'predecessor_terminal',lambda job:False)
    # Two running ancestor jobs + one pending ancestor consume three of eight slots.
    for own_job in ('301','302','303','304','305'):
        r=ledger.reserve(a,sha,'hybrid_train',10)
        ledger.record_submission(a,sha,r['reservation_id'],own_job)
        ledger.mark_started(a,sha,r['reservation_id'],'hybrid_train',10,own_job)
    blocked=ledger.reserve(a,sha,'hybrid_train',10)
    ledger.record_submission(a,sha,blocked['reservation_id'],'306')
    with pytest.raises(GateError,match='lineage GPU concurrency'):
        ledger.mark_started(a,sha,blocked['reservation_id'],'hybrid_train',10,'306')
    ledger.record_submission(original,original_sha,rid,job)
    ledger.mark_started(original,original_sha,rid,'hybrid_train',120,job)
    assert aggregate.cumulative_accounting(a,sha)['predecessor_committed_su']==10
    ledger.reconcile(original,original_sha,rid,job,1800,1,'terminal old queued job')
    ledger.mark_started(a,sha,blocked['reservation_id'],'hybrid_train',10,'306')
    assert aggregate.cumulative_accounting(a,sha)['predecessor_committed_su']==7
