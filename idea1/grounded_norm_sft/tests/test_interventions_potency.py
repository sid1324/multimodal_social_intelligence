"""Synthetic complete evidence tests; these are not measured base-model potency."""
from copy import deepcopy
import math
import pytest
from grounded_norm_sft.interventions.potency import aggregate, assignments, _answer


def evidence(n=64):
    ids = [f'dev-{i}' for i in range(n)]
    schedule = assignments(ids)
    answer = dict(conditional_probabilities=[.3,.3,.4], native_answer_probabilities=[.03,.03,.04],
                  valid_answer_mass=.1, conditional_kl=0., argmax_flip=False, argmax=2,
                  conditional_log_probabilities=[math.log(x) for x in (.3,.3,.4)],
                  native_answer_log_probabilities=[math.log(x) for x in (.03,.03,.04)],
                  answer_logits=[math.log(x) for x in (.3,.3,.4)], answer_logit_changes=[0.,0.,0.])
    rows = []
    for a in schedule:
        grid = {key:deepcopy(answer) for key in ('clean','shuffle')}
        for f in ('FA','D'):
            for c in ('target','random','endpoint'):
                p = deepcopy(answer)
                p.update(conditional_probabilities=[.2,.3,.5], native_answer_probabilities=[.02,.03,.05],
                    conditional_log_probabilities=[math.log(x) for x in (.2,.3,.5)],
                    native_answer_log_probabilities=[math.log(x) for x in (.02,.03,.05)],
                    conditional_kl=sum(x*math.log(x/y) for x,y in zip((.3,.3,.4),(.2,.3,.5))))
                p['answer_logits'] = [math.log(x) for x in (.2,.3,.5)]
                p['answer_logit_changes'] = [math.log(x/y) for x,y in zip((.2,.3,.5),(.3,.3,.4))]
                p['eta'] = 1. if c == 'endpoint' else .25
                p['endpoint'] = dict(family=f,site=a[f+'_layer'],displacement=.01,
                    readout_norm_ratio=[1.], excluded_rms=[1.], postgate_rms={}, projected_norm={})
                if f == 'D':
                    p['endpoint'].update(normalized_rms={},native_epsilon=1e-6,
                                         low_ratio=[False],low_rms=[False],joint_low_signal=[False])
                grid[f+'_'+c] = p
        rows.append(dict(example_id=a['example_id'], assignment=a, grid=grid, source_cache_sha256='a'*64))
    floors = [dict(example_id=a['example_id'],mode=mode,repeat=r,conditional_kl=0.,
                   max_abs_vote_ce_difference_bound=0.,families={f:dict(displacement=0.) for f in ('FA','D')})
              for a in schedule[:4] for mode in ('untouched','disabled') for r in range(10)]
    return dict(evidence_kind='synthetic', eligible_dev_ids=ids, assignments=schedule, rows=rows,
                floors=floors, finite_path=True, pins={k:'a'*64 for k in
                ('model_sha256','processor_sha256','template_sha256')},shuffle_map_sha256='b'*64)


def test_unrun_and_small_cohort_are_not_passes():
    assert aggregate(None)['status'] == 'UNRUN'
    assert aggregate(evidence(63))['status'] == 'DEFER'
    assert not aggregate(evidence(63))['intervention_training_allowed']


def test_synthetic_complete_and_same_block_schedule():
    e = evidence(150)
    assert len(e['rows']) == 128
    assert all(a['FA_layer']//4 == a['D_layer']//4 == a['block'] for a in e['assignments'])
    result = aggregate(e)
    assert result['status'] == 'PASS'
    assert result['evidence_kind'] == 'synthetic'
    assert not result['intervention_training_allowed']
    assert sum(result['families']['D']['by_block'].values()) == 128


@pytest.mark.parametrize('fault', ['floor','grid','row','source','finite','delta','schedule','probability','negative','overflow'])
def test_missing_or_malformed_is_incomplete(fault):
    e = evidence()
    if fault == 'floor': e['floors'].pop()
    if fault == 'grid': del e['rows'][0]['grid']['FA_endpoint']
    if fault == 'row': e['rows'].pop()
    if fault == 'source': e['rows'][0]['source_cache_sha256'] = ''
    if fault == 'finite': e['rows'][0]['grid']['D_target']['conditional_kl'] = float('nan')
    if fault == 'delta': del e['rows'][0]['grid']['D_endpoint']['endpoint']['joint_low_signal']
    if fault == 'schedule': e['assignments'] = list(reversed(e['assignments']))
    if fault == 'probability': e['rows'][0]['grid']['clean']['conditional_probabilities'] = [0.,0.,0.]
    if fault == 'overflow': e['rows'][0]['grid']['clean']['native_answer_log_probabilities'][0] = 1e300
    if fault == 'negative': e['floors'][0]['families']['D']['displacement'] = -1
    assert aggregate(e)['status'] == 'INCOMPLETE'
    assert not aggregate(e)['intervention_training_allowed']


def test_either_family_failure_blocks_both_and_floors_are_actual_maxima():
    e = evidence()
    e['floors'][-1]['families']['D']['displacement'] = .0001
    result = aggregate(e)
    assert result['status'] == 'FAIL' # r strictly exceeds threshold, not equal
    assert result['families']['FA']['passed']
    assert not result['families']['D']['passed']
    assert not result['intervention_training_allowed']
    assert result['branch'] == 'B0/B1 only'
    e = evidence()
    e['floors'][-1]['conditional_kl'] = .001
    assert aggregate(e)['status'] == 'FAIL'


def test_answer_native_mass_conditional_kl_and_no_label_input():
    torch = pytest.importorskip('torch')
    clean = _answer(torch.tensor([1.,2.,3.,4.]), [0,1,2])
    changed = _answer(torch.tensor([2.,1.,3.,4.]), [0,1,2], clean)
    assert sum(clean['conditional_probabilities']) == pytest.approx(1)
    assert clean['valid_answer_mass'] < 1
    assert changed['conditional_kl'] > 0
    assert _answer(torch.tensor([1.,2.,3.,4.]), [0,1,2], clean)['conditional_kl'] == 0


def test_cpu_runner_tiny_cohort_defers_without_native_forward(monkeypatch):
    torch = pytest.importorskip('torch')
    from grounded_norm_sft.interventions import potency
    records = {str(i):dict(payload=dict(support=dict(supported=True)),sha256='a'*64) for i in range(3)}
    monkeypatch.setattr(potency, 'validated_supports', lambda *args, **kwargs: records)
    def forbidden(*args, **kwargs):
        raise AssertionError('small cohort must not run the native model')
    monkeypatch.setattr(potency, 'NativeForward', forbidden)
    model = torch.nn.Linear(2, 2).requires_grad_(False)
    result = potency.run(model, {}, {}, cache_paths={}, pins={}, image_sha256={}, alignment_ids={},
                         shuffle_map={}, shuffle_map_sha256=potency.digest({}))
    assert result['report']['status'] == 'DEFER'
    assert result['rows'] == result['floors'] == []



def test_runner_rejects_unfrozen_or_nonmatching_shuffle():
    torch = pytest.importorskip('torch')
    from grounded_norm_sft.interventions import potency
    with pytest.raises(ValueError, match='frozen CPU'):
        potency.run(torch.nn.Linear(2,2), {}, {}, cache_paths={},pins={},image_sha256={},
                    alignment_ids={},shuffle_map={},shuffle_map_sha256='a'*64)
    with pytest.raises(ValueError, match='shuffle mapping'):
        potency.run(torch.nn.Linear(2,2).requires_grad_(False), {}, {}, cache_paths={},pins={},image_sha256={},
                    alignment_ids={},shuffle_map={},shuffle_map_sha256='a'*64)


@pytest.mark.parametrize('family', ['FA','D'])
def test_native_diagnostic_anchor_is_excluded_endpoint_and_restores(family):
    torch = pytest.importorskip('torch')
    from test_interventions_adapters import fixture_model, masks, site
    from grounded_norm_sft.interventions.native_adapters import diagnostic_eta_one, native_site
    model = fixture_model().eval().requires_grad_(False)
    module = site(model, family)
    source, rows = masks()
    ids = torch.tensor([[1,2,3,4,5,6]])
    captured = []
    def hook(module, args, output):
        captured.append((output[0] if isinstance(output, tuple) else output).detach().clone())
    handle = module.register_forward_hook(hook)
    records = []
    try:
        with torch.no_grad():
            model(ids, use_cache=False)
            with diagnostic_eta_one(module, source=source, rows=rows, diagnostic=records.append):
                model(ids, use_cache=False)
            model(ids, use_cache=False)
            with pytest.raises(ValueError, match='eta=0'):
                with native_site(module, arm='H-T', source=source, rows=rows, eta=1):
                    pass
        assert torch.equal(captured[0][~rows],captured[1][~rows])
        assert torch.equal(captured[0],captured[2])
        r = records[0]
        assert r['eta'] == 1
        assert r['projected_norm']['mixture'] == pytest.approx(r['projected_norm']['excluded'])
        assert r['displacement'] > 0
        assert 'forward' not in module.__dict__
        with pytest.raises(ValueError, match='no_grad'):
            with diagnostic_eta_one(module, source=source, rows=rows, diagnostic=records.append):
                pass
    finally:
        handle.remove()


from test_interventions_reference import setup as native_setup


def test_minimum_cohort_actual_native_runner(native_setup, tmp_path):
    """64 synthetic identities, actual tiny 32-layer native base; no potency claim."""
    import torch
    from dataclasses import replace
    from grounded_norm_sft.interventions.potency import run
    from grounded_norm_sft.interventions.cache import build_record, write_record, digest
    model, serializer, sample, alignment, image = native_setup
    keys = [f'fixture-{i}' for i in range(64)]
    serialized = {k:replace(sample, example_id=k) for k in keys}
    shuffled = {k:replace(sample, example_id=k, task='normlens_shuffle') for k in keys}
    pins = {k:'a'*64 for k in ('model_sha256','processor_sha256','template_sha256')}
    from grounded_norm_sft.interventions.reference import acquire
    probabilities = acquire(model,sample,alignment_ids=alignment).probabilities
    paths = {}
    for key, item in serialized.items():
        record = build_record(item, probabilities,
                              pins=dict(pins,image_sha256='b'*64),alignment_ids=alignment)
        assert record['payload']['support']['supported']
        paths[key] = write_record(tmp_path,record)
    mapping = {k:keys[(i+1)%64] for i,k in enumerate(keys)}
    before = {k:v.clone() for k,v in model.state_dict().items()}
    count = []
    handle = model.register_forward_hook(lambda *args: count.append(1))
    try:
        result = run(model,serialized,shuffled,cache_paths=paths,pins=pins,
            image_sha256={k:'b'*64 for k in keys},alignment_ids=alignment,
            shuffle_map=mapping,shuffle_map_sha256=digest(mapping))
    finally:
        handle.remove()
    assert len(count) == 8*64+80
    assert len(result['rows']) == 64 and len(result['floors']) == 80
    assert result['report']['status'] in ('FAIL','PASS')
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all('forward' not in m.__dict__ for m in model.modules())
    assert not model.training
