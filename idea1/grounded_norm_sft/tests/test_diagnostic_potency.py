"""CPU native diagnostic checks; no assets, optimizers or GPU execution."""
import pytest
import torch
from test_interventions_adapters import fixture_model, masks, site
from grounded_norm_sft.interventions.diagnostic_potency import diagnostic_site, mix_half, parity_pass, difference, AMENDMENT
from grounded_norm_sft.interventions.potency import aggregate


@pytest.mark.parametrize('family',['FA','D'])
def test_true_active_empty_source_and_injected_failure(family):
    model=fixture_model().eval().requires_grad_(False)
    module=site(model,family); source,rows=masks(); source.zero_()
    ids=torch.tensor([[1,2,3,4,5,6]])
    with torch.no_grad():
        clean=model(ids).logits
        calls=[]
        with diagnostic_site(module,source=source,rows=rows,parity=True,counter=calls):
            changed=model(ids).logits
        assert len(calls)==1 and calls[0]['parity']
        delta=difference(clean.float().log_softmax(-1),changed.float().log_softmax(-1))
        assert parity_pass(delta,0.,bool(clean.argmax()==changed.argmax()))
        with diagnostic_site(module,source=source,rows=rows,parity=True):
            hook=module.register_forward_hook(lambda m,a,o: ((o[0]+.1,o[1]) if isinstance(o,tuple) else o+.1))
            try: corrupted=model(ids).logits
            finally: hook.remove()
        assert not parity_pass(difference(clean.log_softmax(-1),corrupted.log_softmax(-1)),0.,True)
    assert 'forward' not in module.__dict__


@pytest.mark.parametrize('family',['FA','D'])
def test_fixed_half_dose_is_frozen_and_nonempty(family):
    model=fixture_model().eval().requires_grad_(False); module=site(model,family)
    source,rows=masks(); calls=[]; diagnostics=[]
    with pytest.raises(ValueError,match='no_grad'):
        with diagnostic_site(module,source=source,rows=rows): pass
    with torch.no_grad():
        with diagnostic_site(module,source=source,rows=rows,counter=calls,diagnostic=diagnostics.append):
            model(torch.tensor([[1,2,3,4,5,6]]))
        assert len(calls)==len(diagnostics)==1
        assert diagnostics[0]['displacement']>0
        with pytest.raises(ValueError,match='nonempty'):
            with diagnostic_site(module,source=source.zero_(),rows=rows): pass
    assert all(p.grad is None for p in model.parameters())


def test_half_boundaries_and_original_schema_rejection():
    clean=torch.tensor([[[2.,4.],[6.,8.]]]); excluded=clean+4
    rows=torch.tensor([[False,True]])
    assert torch.equal(mix_half(clean,excluded,rows),torch.tensor([[[2.,4.],[8.,10.]]]))
    diagnostic=dict(amendment=AMENDMENT,evidence_kind='prospective_frozen_diagnostic',report={'status':'PASS'})
    assert aggregate(diagnostic)['status']=='INCOMPLETE'
    assert not aggregate(diagnostic)['intervention_training_allowed']
    assert not parity_pass(1.0001e-6,0.,True)
    assert not parity_pass(0.,1.0001e-5,True)
    assert not parity_pass(0.,0.,False)


def test_fixed_cohort_rejects_short_before_native_construction(monkeypatch):
    import grounded_norm_sft.interventions.diagnostic_potency as d
    model=torch.nn.Linear(2,2).eval().requires_grad_(False)
    monkeypatch.setattr(d,'validated_supports',lambda *a,**k: {})
    with torch.no_grad(), pytest.raises(ValueError,match='fixed 128'):
        d.run(model,{},cache_paths={},pins={},image_sha256={},alignment_ids={})


def test_wrong_fixed128_cohort_and_malformed_amendment_fail(monkeypatch):
    import grounded_norm_sft.interventions.diagnostic_potency as d
    model=torch.nn.Linear(2,2).eval().requires_grad_(False)
    records={str(i):dict(payload=dict(support=dict(supported=True))) for i in range(128)}
    monkeypatch.setattr(d,'validated_supports',lambda *a,**k: records)
    with torch.no_grad(), pytest.raises(ValueError,match='original frozen assignments'):
        d.run(model,{},cache_paths={},pins={},image_sha256={},alignment_ids={})
    with pytest.raises(ValueError,match='explicit prospective'):
        d.execute_loaded(model,{'phase':'hybrid_potency','diagnostic_amendment':'wrong'},None,
            pins={},alignment_ids={},budget=None)
