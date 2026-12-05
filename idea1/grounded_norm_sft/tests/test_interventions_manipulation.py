from copy import deepcopy
import pytest
from grounded_norm_sft.interventions import manipulation as m


def row(i, supported=True, kl=0., ce=0.):
    return dict(ordinal=i,example_id=str(i),layer=3,family='FA',supported=supported,
                duplicate_skipped=not supported,conditional_kl=kl,ce_difference=ce,abs_ce_difference=abs(ce))


def summary(identity='a', floor=1., mean=0.):
    return dict(identity=dict(checkpoint_sha256=identity,seed=1,operator_sha256='d'),arm='H-T',kl_floor=floor,ce_floor=floor,mean_kl=mean,mean_abs_ce_difference=mean,raw_evidence_sha256='a'*64,votes_sha256='b'*64,
                families={f:dict(count=32,mean_kl=mean,mean_abs_ce_difference=mean) for f in ('FA','D')})


def report(values, checkpoints=None):
    updates=[dict(update=i,window_size=1,exposure=[row(i,kl=v,ce=v)]) for i,v in enumerate(values)]
    checkpoints=checkpoints or [dict(update=0,summary=summary('a')),dict(update=len(values),summary=summary('b'))]
    return m.observational_report(updates,checkpoints,checkpoint_reduction='per_family_mean32',expected_checkpoints=[dict(update=c['update'],identity=summary(k)['identity'],summary_sha256=m.digest(c['summary'])) for c,k in zip(checkpoints,('a','b'))])


def test_exact80percent_boundary_and_checkpoint_condition():
    assert report([0,0,0,0,2])['observationally_inert'] is True
    assert report([0,0,0,2,2])['observationally_inert'] is False
    checkpoints=[dict(update=0,summary=summary('a',mean=2)),dict(update=5,summary=summary('b'))]
    assert report([0]*5,checkpoints)['observationally_inert'] is False


def test_full_window_denominator_and_unsupported_zero_and_tail():
    updates=[dict(update=0,window_size=2,exposure=[row(0,kl=2,ce=2),row(1,False)])]
    cps=[dict(update=0,summary=summary('a',floor=.5)),dict(update=1,summary=summary('b'))]
    result=m.observational_report(updates,cps,checkpoint_reduction='per_family_mean32',expected_checkpoints=[dict(update=c['update'],identity=summary(k)['identity'],summary_sha256=m.digest(c['summary'])) for c,k in zip(cps,('a','b'))])
    assert result['observationally_inert'] is True
    assert result['trajectory'][0]['mean_kl']==1
    assert result['trajectory'][0]['window_size']==2
    updates[0]['exposure'][0]=row(0,False)
    assert m.observational_report(updates,cps,checkpoint_reduction='per_family_mean32',expected_checkpoints=[dict(update=c['update'],identity=summary(k)['identity'],summary_sha256=m.digest(c['summary'])) for c,k in zip(cps,('a','b'))])['status']=='UNAVAILABLE'
    updates[0]['exposure'][0]=row(0,kl=2,ce=2)
    updates[0]['window_size']=3
    assert m.observational_report(updates,cps,checkpoint_reduction='per_family_mean32',expected_checkpoints=[dict(update=c['update'],identity=summary(k)['identity'],summary_sha256=m.digest(c['summary'])) for c,k in zip(cps,('a','b'))])['status']=='UNAVAILABLE'


@pytest.mark.parametrize('fault',['missing','initial','final','nan','identity','negative','unsupported'])
def test_unavailable_never_inert(fault):
    updates=[dict(update=0,window_size=1,exposure=[row(0)])]
    cps=[dict(update=0,summary=summary('a')),dict(update=1,summary=summary('b'))]
    if fault=='missing': cps.pop()
    if fault=='initial': cps[0]['update']=1
    if fault=='final': cps[-1]['update']=0
    if fault=='nan': updates[0]['exposure'][0]['conditional_kl']=float('nan')
    if fault=='identity': cps[-1]['summary']['identity']='changed'
    if fault=='negative': cps[-1]['summary']['ce_floor']=-1
    if fault=='unsupported': updates[0]['exposure'][0]=row(0,False,kl=.1)
    result=m.observational_report(updates,cps,checkpoint_reduction='per_family_mean32',expected_checkpoints=[dict(update=u,identity=summary(k)['identity'],summary_sha256=m.digest(cps[j]['summary'] if j<len(cps) else summary(k))) for j,(u,k) in enumerate(((0,'a'),(1,'b')))])
    assert result['status']=='UNAVAILABLE' and result['observationally_inert'] is None


from test_interventions_reference import setup as native_setup


def test_actual_tiny_native144_forwards_and_exact_clean_reuse(native_setup,tmp_path):
    from dataclasses import replace
    from grounded_norm_sft.interventions.cache import build_record,write_record
    from grounded_norm_sft.interventions.reference import acquire
    from grounded_norm_sft.interventions.forward import NativeForward,validated_supports
    import torch
    model,serializer,sample,alignment,image=native_setup
    keys=[f'c2-{i}' for i in range(64)]
    serialized={k:replace(sample,example_id=k) for k in keys}
    pins={k:'a'*64 for k in ('model_sha256','processor_sha256','template_sha256')}
    probabilities=acquire(model,sample,alignment_ids=alignment).probabilities
    paths={k:write_record(tmp_path,build_record(item,probabilities,pins=dict(pins,image_sha256='b'*64),alignment_ids=alignment)) for k,item in serialized.items()}
    kwargs=dict(cache_paths=paths,pins=pins,image_sha256={k:'b'*64 for k in keys},alignment_ids=alignment)
    records=validated_supports(serialized,**kwargs)
    schedule=m.assignments(keys)
    ident=m.identity(checkpoint_sha256='c'*64,seed=1,operator_sha256='d'*64,serialized=serialized,records=records,schedule=schedule[:32])
    native=NativeForward(model,alignment_ids=alignment); native.bind(serialized)
    with torch.no_grad():
        logits,ids=native(sample.task,serialized[keys[0]])
    answer=m._answer(logits,ids)
    clean=dict(identity=ident,rows=[dict(example_id=a['example_id'],answer=deepcopy(answer),answer_token_ids=list(ids)) for a in schedule[:32]])
    calls=[]; handle=model.register_forward_hook(lambda *args:calls.append(1))
    before={k:v.clone() for k,v in model.state_dict().items()}
    try:
        evidence=m.run(model,serialized,frozen_assignments=schedule,clean_predictions=clean,checkpoint_sha256='c'*64,seed=1,operator_sha256='d'*64,arm='H-T',**kwargs)
    finally:
        handle.remove()
    assert len(calls)==144
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all('forward' not in mod.__dict__ for mod in model.modules())
    votes={k:[.2,.3,.5] for k in keys}
    result=m.checkpoint_summary(evidence,expected_identity=ident,votes=votes,operator_locked=True)
    assert len(result['measurements'])==64 and result['ce_floor']==0
    assert evidence['rows'][0]['clean'] is clean['rows'][0]['answer']
    with pytest.raises(ValueError,match='locked'):
        m.checkpoint_summary(evidence,expected_identity=ident,votes=votes,operator_locked=False)
    clean['identity']=dict(ident,seed=2)
    with pytest.raises(ValueError,match='identity'):
        m.run(model,serialized,frozen_assignments=schedule,clean_predictions=clean,checkpoint_sha256='c'*64,seed=1,operator_sha256='d'*64,arm='H-T',**kwargs)


def test_vote_ce_is_exact_join_not_classwise_bound():
    import math
    def answer(native):
        z=sum(native)
        return dict(native_answer_log_probabilities=[math.log(x) for x in native],
                    conditional_log_probabilities=[math.log(x/z) for x in native],
                    answer_logits=[math.log(x) for x in native])
    clean=answer([.1,.2,.3]); changed=answer([.2,.1,.3])
    kl,ce=m._effect(clean,changed,[.5,.5,0])
    assert kl>0
    assert ce==pytest.approx(0,abs=1e-15) # Cancellation is real; classwise max would be log2.
    _,ce=m._effect(clean,changed,[1,0,0])
    assert ce==pytest.approx(-math.log(2))


@pytest.mark.parametrize('fault',['seed','operator_sha256','inputs','cursor'])
def test_checkpoint_lineage_and_cursor_bound(fault):
    updates=[dict(update=0,window_size=1,exposure=[row(0)])]
    cps=[dict(update=0,summary=summary('a')),dict(update=1,summary=summary('b'))]
    expected=[dict(update=c['update'],identity=deepcopy(c['summary']['identity']),summary_sha256=m.digest(c['summary'])) for c in cps]
    if fault=='cursor':
        cps[1]['update']=2
    else:
        cps[1]['summary']['identity'][fault]='changed'
        expected[1]['identity']=deepcopy(cps[1]['summary']['identity'])
        expected[1]['summary_sha256']=m.digest(cps[1]['summary'])
    assert m.observational_report(updates,cps,checkpoint_reduction='per_family_mean32',expected_checkpoints=expected)['status']=='UNAVAILABLE'


@pytest.mark.parametrize('fault',['mass','logits'])
def test_clean_prediction_consistency(fault):
    import torch
    answer=m._answer(torch.tensor([1.,2.,3.,4.]),[0,1,2])
    if fault=='mass': answer['native_answer_log_probabilities']=[0.,0.,0.]
    if fault=='logits': answer['answer_logits'][0]+=1
    with pytest.raises(ValueError):
        m._validate_answer(answer)


def test_clean_recorder_uses_supplied_logits_without_forward():
    import torch
    ident=dict(assignments=[dict(example_id='one')])
    logits=torch.tensor([1.,2.,3.,4.])
    clean=m.record_clean(ident,[('one',logits,[0,1,2])])
    assert clean['rows'][0]['answer']['answer_logits']==[1.,2.,3.]
    with pytest.raises(ValueError,match='order'):
        m.record_clean(ident,[('other',logits,[0,1,2])])


def test_runner_refuses_rmatch_and_shortened_original_cohort_before_forward():
    kwargs=dict(frozen_assignments=m.assignments([str(i) for i in range(32)]),clean_predictions={},
        checkpoint_sha256='a'*64,seed=1,operator_sha256='b'*64,cache_paths={},pins={},image_sha256={},alignment_ids={})
    with pytest.raises(ValueError,match='H-Rmatch'):
        m.run(None,{},arm='H-Rmatch',**kwargs)
    with pytest.raises(ValueError,match='cohort'):
        m.run(None,{},arm='H-T',**kwargs)


def test_checkpoint_reduction_must_be_explicit_and_each_family_mean32_pass():
    updates=[dict(update=0,window_size=1,exposure=[row(0)])]
    cps=[dict(update=0,summary=summary('a')),dict(update=1,summary=summary('b'))]
    cps[1]['summary']['families']['D']['mean_kl']=1.5
    cps[1]['summary']['mean_kl']=.75 # Pooled64 is descriptive and cannot hide D.
    expected=[dict(update=c['update'],identity=c['summary']['identity'],summary_sha256=m.digest(c['summary'])) for c in cps]
    result=m.observational_report(updates,cps,expected_checkpoints=expected)
    assert result['status']=='UNAVAILABLE' and 'unfrozen' in result['reasons'][0]
    result=m.observational_report(updates,cps,expected_checkpoints=expected,checkpoint_reduction='per_family_mean32')
    assert result['status']=='AVAILABLE' and result['observationally_inert'] is False
    cps[1]['summary']['families']['D']['mean_kl']=0
    assert m.observational_report(updates,cps,expected_checkpoints=expected,checkpoint_reduction='per_family_mean32')['status']=='UNAVAILABLE'
