"""Prospective family capability, route losses and evidence guards (CPU only)."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from test_eta050_training import spec as parent_spec, DIAG
from test_interventions_reference import setup
from test_interventions_trainer import fixture as trainer_fixture
from grounded_norm_sft.hashing import sha256_file, sha256_bytes, compact_json_bytes
from grounded_norm_sft.io_utils import write_once_json, read_json
from grounded_norm_sft.interventions.cache import digest
from grounded_norm_sft.interventions import eta050, family_controls as family
from grounded_norm_sft.schedules import build_training_schedule

ROOT=Path(__file__).resolve().parents[1]
RECEIPT=ROOT/'provenance/USER_ETA050_FAMILY_CONTROLS_APPROVAL_20261024.txt'


def family_spec():
    return dict(protocol=family.PROTOCOL,eta=.5,arms=list(family.ARMS),support_policy=family.SUPPORT_POLICY,
        parent_amendment_sha256=digest(parent_spec()),user_approval=dict(path=str(RECEIPT),sha256=sha256_file(RECEIPT)))


@pytest.fixture(scope='module')
def parent():
    return eta050.validate_protocol(parent_spec())


@pytest.fixture(scope='module')
def capability(parent):
    return family.validate_family_protocol(parent,family_spec())


def test_original_identity_and_family_scope_stay_separate(capability,parent):
    assert family.parent_identity(capability)==parent.as_dict()
    assert not family.is_family(parent) and family.is_family(capability)
    for arm in family.ARMS:
        eta050.require_arm(arm,capability)
        with pytest.raises(ValueError,match='H-T/H-R only'):eta050.require_arm(arm,parent)
    for arm in ('H-T','H-R','H-Rmatch','F-R','D-R'):
        with pytest.raises(ValueError,match='F-T/D-T only'):eta050.require_arm(arm,capability)
    with pytest.raises(ValueError,match='original eta050 parent'):
        eta050.launch_protocol(dict(family_control_amendment=family_spec()))
    with pytest.raises(ValueError,match='original H-T/H-R parent'):
        family.validate_family_protocol(capability,family_spec())
    with pytest.raises(ValueError,match='original dose'):
        eta050.require_dose(.25,capability)


@pytest.mark.parametrize('field,value',[('arms',['F-T','D-T','H-Rmatch']),('eta',.25),
    ('support_policy','random_family'),('parent_amendment_sha256','0'*64),('protocol','untrusted')])
def test_family_spec_mutation_refused(field,value,parent):
    spec=family_spec();spec[field]=value
    with pytest.raises(ValueError,match='explicit F-T/D-T'):
        family.validate_family_protocol(parent,spec)


def test_exact_receipt_required(tmp_path,parent):
    spec=family_spec();bad=tmp_path/'approval.txt';bad.write_text(RECEIPT.read_text()+'\nchanged')
    spec['user_approval']=dict(path=str(bad),sha256=sha256_file(bad))
    with pytest.raises(ValueError,match='approval bytes/quote'):
        family.validate_family_protocol(parent,spec)


@pytest.mark.parametrize('arm,route',[('F-T','FA'),('D-T','D')])
def test_family_native_update_preserves_single_route_and_loss(setup,tmp_path,capability,arm,route):
    trainer=trainer_fixture(setup,tmp_path,arm=arm,eta=.5,epochs=3,dose_protocol=capability)
    assert {row['site_family'] for row in trainer.schedule['rows']}=={route}
    baseline=build_training_schedule(['sample'],['bank'],17,3,'B1')
    for row,clean in zip(trainer.schedule['rows'],baseline['rows']):
        exposure=lambda r:{k:v for k,v in r.items() if k not in ('site_family','site_layer','base_entry')}
        assert exposure(row)==exposure(clean)
    stats=trainer.run_update(0)
    assert stats['loss']==pytest.approx(stats['mean_ce_normlens']+.25*stats['mean_ce_normbank'])
    assert all(row['family']==route for row in stats['exposure'])
    assert stats['duplicate_skips']==0
    assert trainer.identity['protocol']['dose_protocol']==capability.as_dict()
    assert all('forward' not in vars(module) for module in trainer.model.modules())


def test_family_profile_paired_scope_and_parent_proof(capability,parent,monkeypatch):
    from grounded_norm_sft.interventions import profiling, training_cache_source
    template=json.loads((ROOT/'configs/hybrid_eta050_profile_preseal_v1.template.json').read_text())
    profile=template['profile'];profile.update(selected_core_arms=list(family.ARMS))
    diagnostic=read_json(DIAG);cache_sha=diagnostic['cache_index_sha256']
    launch=dict(profile=profile,seed=17,horizon=dict(epochs=3),split='train',
        training_amendment=parent_spec(),family_control_amendment=family_spec(),
        potency=str(DIAG),potency_sha256=sha256_file(DIAG),
        train_cache_index='cache',train_cache_index_sha256=cache_sha,
        dev_cache_index='cache',dev_cache_index_sha256=cache_sha)
    monkeypatch.setattr(eta050,'validate_protocol',lambda spec:parent)
    monkeypatch.setattr(profiling,'read_json',lambda path,**kwargs:read_json(path))
    monkeypatch.setattr(profiling,'verify_sidecar',lambda path:None)
    monkeypatch.setattr(profiling,'sha256_file',lambda path:sha256_file(DIAG) if str(path)==str(DIAG) else cache_sha)
    monkeypatch.setattr(training_cache_source,'verify_cache_sources',lambda launch:None)
    assert profiling.validate_profile_launch(launch)['dose']==.5
    for mutation in (dict(selected_core_arms=['F-T']),dict(complete_updates_per_arm=1),dict(measure_overheads=False)):
        bad=deepcopy(launch);bad['profile'].update(mutation)
        with pytest.raises(ValueError,match='paired F-T/D-T'):
            profiling.validate_profile_launch(bad)
    # The profile's native acceptance helper must use the original H-T parent,
    # while the family update identity retains its separately validated capability.
    assert family.parent_identity(capability)==parent.as_dict()


def family_evidence(tmp_path,capability):
    launch=dict(seed=17,authorization=dict(source_snapshot_sha256='a'*64,source_manifest_sha256='b'*64),
        train_cache_index_sha256='c'*64,dev_cache_index_sha256='d'*64,
        data=dict(normlens_manifest_sha256='e'*64,normbank_manifest_sha256='f'*64))
    schedules={arm:build_training_schedule(['sample'],['bank'],17,3,arm) for arm in (*family.ARMS,'B1')}
    frozen=dict(sha256='1'*64,frozen_tensors=760)
    clean=dict(identity=dict(arm='B1',seed=17,epochs=3,pins_sha256='2'*64,
        normlens_manifest_sha256='e'*64,normbank_manifest_sha256='f'*64,
        schedule_sha256=sha256_bytes(compact_json_bytes(schedules['B1'])),lora_init_sha256='3'*64),frozen_state=frozen)
    def artifact(name,data):
        path=tmp_path/(name+'.json');write_once_json(path,data)
        return dict(path=str(path),sha256=sha256_file(path))
    acceptance=dict(dose_protocol=family.parent_identity(capability),native_acceptance_role=family.SHARED_PROOF,
        family_profile_protocol_sha256=digest(capability.as_dict()))
    acceptance_ref=artifact('parent-acceptance',acceptance)
    profile=dict(schema='gn_hybrid_preseal_update_profile_v1',status='COMPLETE',seed=17,epochs=3,
        selected_core_arms=list(family.ARMS),dose_protocol=capability.as_dict(),
        source_snapshot_sha256='a'*64,source_manifest_sha256='b'*64,runtime_pins_sha256='2'*64,
        train_cache_index_sha256='c'*64,dev_cache_index_sha256='d'*64,native_acceptance=acceptance_ref,
        arms={arm:dict(arm=arm,seed=17,status='COMPLETE',completed_updates=2,
            schedule_sha256=digest(schedules[arm]),initialization=dict(adapter_init='3'*64,frozen_model=frozen))
            for arm in family.ARMS})
    profile_ref=artifact('family-profile',profile)
    seal=dict(artifacts=dict(acceptance=acceptance_ref,family_profile=profile_ref,matched_clean=artifact('matched-clean',clean)))
    artifacts=dict(acceptance=acceptance,runtime_feasibility=dict(arms={arm:dict(measurement_artifacts=[profile_ref]) for arm in family.ARMS}))
    return launch,seal,artifacts,schedules,profile,clean


@pytest.mark.parametrize('fault',[None,'parent_proof','family_fingerprint','clean_seed','clean_init','clean_exposure','incomplete_route','wrong_route','unbound_profile'])
def test_main_family_evidence_guard(capability,tmp_path,fault):
    launch,seal,artifacts,schedules,profile,clean=family_evidence(tmp_path,capability)
    if fault=='parent_proof':artifacts['acceptance']['dose_protocol']=capability.as_dict()
    elif fault=='family_fingerprint':artifacts['acceptance']['family_profile_protocol_sha256']='0'*64
    elif fault=='unbound_profile':artifacts['runtime_feasibility']['arms']['F-T']['measurement_artifacts']=[]
    else:
        if fault=='clean_seed':clean['identity']['seed']=29
        elif fault=='clean_init':clean['identity']['lora_init_sha256']='0'*64
        elif fault=='clean_exposure':clean['identity']['schedule_sha256']='0'*64
        elif fault=='incomplete_route':profile['arms']['F-T']['completed_updates']=1
        elif fault=='wrong_route':profile['arms']['D-T']['schedule_sha256']=digest(schedules['F-T'])
        if fault:
            key,data=('matched_clean',clean) if fault.startswith('clean_') else ('family_profile',profile)
            path=tmp_path/'mutated.json';write_once_json(path,data)
            seal['artifacts'][key]=dict(path=str(path),sha256=sha256_file(path))
    if fault:
        with pytest.raises(ValueError):family.validate_family_evidence(launch,seal,artifacts,capability,schedules,'2'*64)
    else:
        assert family.validate_family_evidence(launch,seal,artifacts,capability,schedules,'2'*64)['matched_clean']==clean


@pytest.mark.parametrize('arm',family.ARMS)
def test_actual_family_profile_updates_and_both_family_c2_overheads(tmp_path,capability,arm):
    from grounded_norm_sft.interventions.fixture import training_fixture
    from grounded_norm_sft.interventions.trainer import HybridTrainer
    from grounded_norm_sft.interventions.profiling import measure_updates, measure_overheads
    model,original,dev,budget=training_fixture(tmp_path,epochs=3,arm=arm)
    trainer=HybridTrainer(model,original.schedule,original.nl_in,original.nl_q,original.nb_in,original.nb_q,
        cache_paths={k:tmp_path/'cache'/(digest(v['payload']['provenance'])+'.json') for k,v in original.records.items()},
        pins=dev.pins,image_sha256={k:'b'*64 for k in original.nl_in},alignment_ids=dev.alignment,
        protocol_identity={'fixture_only':'family-route-test'},eta=.5,dose_protocol=capability,
        expected_lora_total=sum(p.numel() for p in original.params))
    result=measure_overheads(model,dev.inputs,dev.paths,dev.assignments,pins=dev.pins,
        alignment_ids=dev.alignment,seed=17,operator=dev.operator,arm=arm,budget=budget,
        checkpoint=trainer.identity['adapter_init'],dose_protocol=capability)
    assert result['status']=='COMPLETE' and result['c2_perturbed_forwards']==64
    assert result['c2_floor_forwards']==80 and result['native_dev_seconds']>0
    updates=measure_updates(model,trainer,requested=2,budget=budget)
    assert updates['status']=='COMPLETE' and updates['completed_updates']==2
    assert {family for row in updates['updates'] for family in row['families']}==({'FA'} if arm=='F-T' else {'D'})
