"""Prospective dose is explicit and retains autograd through native replay."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from torch.utils.checkpoint import checkpoint
from test_interventions_adapters import fixture_model, masks, site
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import read_json
from grounded_norm_sft.interventions.eta050 import validate_protocol, validate_diagnostic, PROTOCOL
from grounded_norm_sft.interventions.native_adapters import native_site
from grounded_norm_sft.interventions.potency import aggregate

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT/'provenance/psc_revised_potency_49715255/diagnostic.json'
ORIGINAL = ROOT/'provenance/psc_hybrid_potency_49713598/runs/hybrid_potency/dev_fixed128_v1/potency-726fde9660d99235869dacc8cefaf3ca9e619619329d29d71e9ed39b491170d9.json'
APPROVAL = ROOT/'provenance/USER_ETA050_AMENDMENT_APPROVAL_20261023.txt'


def spec():
    return dict(protocol=PROTOCOL, eta=.5, **{k:dict(path=str(p),sha256=sha256_file(p)) for k,p in
        [('diagnostic',DIAG),('original_potency',ORIGINAL),('user_approval',APPROVAL)]})


@pytest.fixture(scope='module')
def protocol():
    return validate_protocol(spec())


def test_actual_artifact_is_separate_and_immutable(protocol, tmp_path):
    assert protocol.as_dict()['eta']==.5
    assert aggregate(read_json(DIAG))['status']=='INCOMPLETE'
    bad=spec();bad['diagnostic']['sha256']='0'*64
    with pytest.raises(ValueError,match='bytes'):
        validate_protocol(bad)
    original=read_json(ORIGINAL);data=read_json(DIAG)
    for mutate in [lambda p:p['parity'].pop(),
                   lambda p:p['parity'][0]['differences'].update(logprobs=1.1e-6),
                   lambda p:p['rows'][0]['grid']['D_target']['endpoint'].update(mask_sha256='0'*64),
                   lambda p:p['rows'][0]['grid']['clean']['answer_logits'].__setitem__(0,0),
                   lambda p:p['rows'][0]['grid']['D_target'].update(conditional_kl_float64=99),
                   lambda p:p['rows'][0]['grid']['D_target'].update(conditional_kl_float64=float('nan')),
                   lambda p:p['rows'][0]['grid']['D_target'].update(eta=.25)]:
        bad=deepcopy(data);mutate(bad)
        with pytest.raises(ValueError):validate_diagnostic(bad,original)


@pytest.mark.parametrize('family',['FA','D'])
def test_half_native_backward_and_checkpoint_replay(family,protocol):
    model=fixture_model().train()
    module=site(model,family);source,rows=masks()
    ids=torch.tensor([[1,2,3,4,5,6]])
    original=deepcopy(model.state_dict())
    with pytest.raises(ValueError,match='validated'):
        with native_site(module,arm='H-T',source=source,rows=rows,eta=.5):pass
    def forward(dummy):
        return model(ids).logits + dummy*0
    def grads(replay):
        model.load_state_dict(original);model.zero_grad(set_to_none=True)
        dummy=torch.zeros((),requires_grad=True)
        with native_site(module,arm='H-T',source=source,rows=rows,eta=.5,protocol=protocol):
            logits=checkpoint(forward,dummy,use_reentrant=False) if replay else forward(dummy)
            logits.square().mean().backward()
        result={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
        assert result and all(torch.isfinite(g).all() for g in result.values())
        assert any(g.abs().sum()>0 for n,g in result.items() if ('proj' in n or 'norm' in n))
        assert 'forward' not in module.__dict__
        return logits.detach(),result
    plain,g=grads(False);replayed,h=grads(True)
    torch.testing.assert_close(plain,replayed,rtol=0,atol=0)
    assert g.keys()==h.keys()
    for n in g:torch.testing.assert_close(g[n],h[n],rtol=0,atol=0)


def test_profile_requires_actual_amendment_diagnostic_and_dev_cache(protocol, tmp_path, monkeypatch):
    from grounded_norm_sft.interventions import training_cache_source
    monkeypatch.setattr(training_cache_source,'verify_cache_sources',lambda launch:None)
    from grounded_norm_sft.interventions.profiling import validate_profile_launch
    from grounded_norm_sft.io_utils import write_once_json
    cache=tmp_path/'cache.json';write_once_json(cache,dict(complete=True))
    diagnostic=tmp_path/'diagnostic.json';diagnostic.write_bytes(DIAG.read_bytes())
    diagnostic.with_suffix('.json.sha256').write_text(sha256_file(diagnostic)+'\n')
    launch=dict(profile=dict(selected_core_arms=['H-T','H-R'],complete_updates_per_arm=1),
        seed=17,horizon=dict(epochs=3),split='train',potency=str(diagnostic),potency_sha256=sha256_file(diagnostic),
        train_cache_index=str(cache),train_cache_index_sha256=sha256_file(cache),
        dev_cache_index=str(cache),dev_cache_index_sha256=sha256_file(cache))
    with pytest.raises(ValueError,match='actual frozen-base'):
        validate_profile_launch(launch)
    launch['training_amendment']=spec()
    with pytest.raises(ValueError,match='dev cache'):
        validate_profile_launch(launch)
    # The real immutable dev index bytes are checked independently by the
    # pipeline's existing index/source/coverage reader before model updates.
    from grounded_norm_sft.interventions import profiling
    expected=read_json(DIAG)['cache_index_sha256']
    original_hash=profiling.sha256_file
    from unittest.mock import patch
    launch['dev_cache_index_sha256']=expected
    with patch.object(profiling,'sha256_file',side_effect=lambda p:expected if str(p)==str(cache) else original_hash(p)):
        launch['train_cache_index_sha256']=expected
        assert validate_profile_launch(launch)['dose']==.5


def test_revised_seal_cannot_reuse_original_identity(protocol,tmp_path,monkeypatch):
    from grounded_norm_sft.interventions import training_cache_source
    monkeypatch.setattr(training_cache_source,'verify_cache_sources',lambda launch:None)
    from test_interventions_seal_b import sealed
    from grounded_norm_sft.interventions.gates import validate_seal_b
    launch=sealed(tmp_path,read_json(DIAG))
    launch['training_amendment']=spec()
    with pytest.raises(ValueError,match='same eta050'):
        validate_seal_b(launch,'e'*64)


@pytest.mark.parametrize('arm',['F-T','D-T'])
def test_amended_profile_seal_and_trainer_refuse_family_ablation(arm,protocol,tmp_path,monkeypatch):
    from grounded_norm_sft.interventions.profiling import validate_profile_launch
    from grounded_norm_sft.interventions.gates import validate_seal_b
    from grounded_norm_sft.interventions.trainer import HybridTrainer
    from grounded_norm_sft.interventions import profiling
    from test_interventions_seal_b import sealed
    # Reach the amended profile scope guard without inventing cache evidence.
    monkeypatch.setattr(profiling,'verify_sidecar',lambda path:None)
    monkeypatch.setattr(profiling,'sha256_file',lambda path:sha256_file(DIAG))
    monkeypatch.setattr(profiling,'read_json',lambda path,**kwargs:read_json(path))
    launch=dict(profile=dict(selected_core_arms=[arm],complete_updates_per_arm=1),
        seed=17,horizon=dict(epochs=3),split='train',training_amendment=spec(),
        **{key:str(DIAG) for key in ('train_cache_index','dev_cache_index','potency')},
        **{key+'_sha256':sha256_file(DIAG) for key in ('train_cache_index','dev_cache_index','potency')})
    with pytest.raises(ValueError,match='H-T/H-R only'):
        validate_profile_launch(launch)
    seal_launch=sealed(tmp_path,read_json(DIAG));seal_launch.update(arm=arm,training_amendment=spec())
    with pytest.raises(ValueError,match='H-T/H-R only'):
        validate_seal_b(seal_launch,'e'*64)
    with pytest.raises(ValueError,match='H-T/H-R only'):
        HybridTrainer(None,dict(arm=arm),{},{},{},{},cache_paths={},pins={},image_sha256={},
            alignment_ids={},protocol_identity={},eta=.5,dose_protocol=protocol)
