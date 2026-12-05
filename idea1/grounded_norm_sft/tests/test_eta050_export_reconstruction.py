"""Export reconstructs the training dose/cache identity before selecting any adapter."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from grounded_norm_sft.interventions import export_pipeline, cache
from test_eta050_training import spec


@pytest.mark.parametrize('amended',[False,True])
def test_export_reconstructs_training_dose_and_both_acquisitions(amended,monkeypatch):
    from grounded_norm_sft.interventions import data,pipeline,trainer,gates,training_cache_source,eta050
    from grounded_norm_sft.runtime import pins,lora
    from grounded_norm_sft import schedules
    dose=eta050.validate_protocol(spec()) if amended else None
    launch={'training_amendment':spec(),'data':dict(normbank_manifest='nb',normbank_manifest_sha256='b'*64,normlens_manifest='nl',normlens_manifest_sha256='a'*64,normlens_image_dir='images'),'paths':dict(training_run_dir='hybrid_H-T_'+cache.digest({'same':'training'})[:16],model_dir='base',processor_dir='processor',output_root='out'),'train_cache_index':'train-index','dev_cache_index':'dev-index','seed':17,'arm':'H-T','seal_b':{'sha256':'seal'},'operator_plan':{'sha256':'operator'},'export':dict(fixture_ids=['dev'],child_timeout_seconds=30),'authorization':dict(source_snapshot_sha256='source',source_manifest_sha256='manifest')}
    if not amended:launch.pop('training_amendment')
    class Inputs(dict):
        def __init__(self,*args,task=None,split=None,**kw):
            super().__init__({split:object()});self.targets={split:(1.,0.,0.)};self.image_sha256={};self._identity={'launch_provenance':{'source_snapshot_sha256':'consumer','runtime_pins_sha256':'pins'}}
        @property
        def identity(self):return deepcopy(self._identity)
    train=Inputs(split='train');calls=[]
    monkeypatch.setattr(data,'ManifestInputs',Inputs)
    monkeypatch.setattr(gates,'validate_seal_b',lambda *a:({'chronology':'frozen'},{}))
    monkeypatch.setattr(pins,'load_pins',lambda:({},'pins'))
    monkeypatch.setattr(schedules,'build_training_schedule',lambda *a:{'schedule':'same'})
    monkeypatch.setattr(lora,'apply_lora',lambda model,seed:(model,{}))
    def bind(launch,inputs,kind):
        calls.append(kind)
        if amended:inputs._identity['launch_provenance']['source_snapshot_sha256']=kind+'-producer'
    monkeypatch.setattr(training_cache_source,'bind_cache_source',bind)
    def validate(index,inputs,**kw):
        kind='train' if index=='train-index' else 'dev'
        assert inputs.identity['launch_provenance']['source_snapshot_sha256']==(kind+'-producer' if amended else 'consumer')
        assert inputs.identity['launch_provenance']['runtime_pins_sha256']=='pins'
        return ({},[])
    monkeypatch.setattr(pipeline,'validate_index',validate)
    def construct(*a,**kw):
        assert kw['eta']==(.5 if amended else .25)
        assert (kw['dose_protocol'].as_dict() if amended else kw['dose_protocol'])==(dose.as_dict() if amended else None)
        assert kw['protocol_identity']==dict(seal_b_sha256='seal',checkpoint_reduction='per_family_mean32',operator_plan_sha256='operator',chronology='frozen')
        return SimpleNamespace(identity={'same':'training'})
    monkeypatch.setattr(trainer,'HybridTrainer',construct)
    def selected(*args,**kw):
        assert all(isinstance(v,str) for v in kw['identity'].values())
        if amended:assert kw['identity']['dose_protocol_sha256']==cache.digest(dose.as_dict())
        else:assert 'dose_protocol_sha256' not in kw['identity']
        return {'status':'selected-exact-training'}
    monkeypatch.setattr(export_pipeline,'export_selected',selected)
    result=export_pipeline.execute_loaded(object(),SimpleNamespace(processor=object()),launch,train,pins=dict(model_sha256='m',processor_sha256='p',template_sha256='t'),alignment_ids={},budget=SimpleNamespace(check=lambda:None))
    assert calls==['train','dev'] and result['status']=='selected-exact-training'


def test_bad_dose_evidence_rejected_before_export(monkeypatch):
    from grounded_norm_sft.interventions import gates
    from grounded_norm_sft.runtime import pins
    monkeypatch.setattr(gates,'validate_seal_b',lambda *a:({},{}))
    monkeypatch.setattr(pins,'load_pins',lambda:({},'pins'))
    bad=spec();bad['diagnostic']['sha256']='0'*64
    with pytest.raises(ValueError,match='artifact bytes mismatch'):
        export_pipeline.execute_loaded(None,None,{'training_amendment':bad},None,pins={},alignment_ids={},budget=None)

@pytest.mark.parametrize('amended',[False,True])
def test_real_tiny_reconstruction_preserves_entire_run_identity(tmp_path,amended):
    from grounded_norm_sft.interventions.fixture import training_fixture
    from grounded_norm_sft.interventions.trainer import HybridTrainer
    from grounded_norm_sft.interventions.cache import write_record
    from grounded_norm_sft.interventions.eta050 import validate_protocol
    protocol=validate_protocol(spec()) if amended else None
    identities=[]
    for index in (0,1):
        model,t,_,_=training_fixture(tmp_path/str(index),epochs=3)
        paths={k:write_record(tmp_path/'shared',v) for k,v in t.records.items()}
        rebuilt=HybridTrainer(model,t.schedule,t.nl_in,t.nl_q,t.nb_in,t.nb_q,
            cache_paths=paths,pins=t.identity['pins'],image_sha256={k:'b'*64 for k in t.nl_in},
            alignment_ids=t.forward.alignment_ids,protocol_identity={'seal_b_sha256':'unchanged-trained-seal'},
            eta=.5 if amended else .25,dose_protocol=protocol,
            expected_lora_total=sum(p.numel() for _,p in t.named_params))
        identities.append(rebuilt.identity)
    assert identities[0]==identities[1]
    assert identities[0]['protocol']['seal_b_sha256']=='unchanged-trained-seal'
    assert identities[0]['eta']==(.5 if amended else .25)
