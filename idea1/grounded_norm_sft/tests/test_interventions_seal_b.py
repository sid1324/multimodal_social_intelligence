"""Seal B negative tests: passing arithmetic is never production authority."""
from pathlib import Path
import pytest
from grounded_norm_sft.interventions.gates import validate_seal_b
from grounded_norm_sft.io_utils import write_once_json
from grounded_norm_sft.hashing import sha256_file
from test_interventions_potency import evidence


def sealed(tmp_path,potency,reduction='per_family_mean32'):
    launch=dict(arm='H-T',seed=17,horizon=dict(epochs=3),operator_plan=dict(sha256='a'*64),
        authorization=dict(source_snapshot_sha256='b'*64,source_manifest_sha256='c'*64),
        seal_a=dict(sha256='d'*64))
    artifacts={}
    for name,value in dict(train_cache=dict(complete=True),dev_cache=dict(complete=True),
                           potency=potency,runtime_feasibility={},acceptance={}).items():
        path=tmp_path/(name+'.json'); write_once_json(path,value)
        artifacts[name]=dict(path=str(path),sha256=sha256_file(path))
        if name in ('train_cache','dev_cache'):
            launch[name+'_index']=str(path);launch[name+'_index_sha256']=sha256_file(path)
    seal=dict(schema='gn_hybrid_seal_b_v1',checkpoint_reduction=reduction,operator_locked=True,
        chronology='baseline_first_then_frozen_base_screen_before_hybrid_training',artifacts=artifacts,
        operator_plan_sha256='a'*64,source_snapshot_sha256='b'*64,source_manifest_sha256='c'*64,
        seal_a_sha256='d'*64,runtime_pins_sha256='e'*64,arm='H-T',seed=17,epochs=3)
    path=tmp_path/'seal.json';write_once_json(path,seal)
    launch['seal_b']=dict(path=str(path),sha256=sha256_file(path))
    return launch


@pytest.mark.parametrize('kind',['synthetic_pass','bare_pass','nonfinite'])
def test_arithmetic_or_missing_native_evidence_refused(tmp_path,kind):
    potency=evidence() if kind!='bare_pass' else dict(report=dict(status='PASS'))
    if kind=='nonfinite':potency['rows'][0]['grid']['D_target']['conditional_kl']=float('nan')
    launch=sealed(tmp_path,potency)
    with pytest.raises(ValueError,match='native both-family|nonfinite'):
        validate_seal_b(launch,'e'*64)


def test_reduction_required_before_h_run(tmp_path):
    launch=sealed(tmp_path,evidence(),reduction=None)
    with pytest.raises(ValueError,match='per_family_mean32 before H'):
        validate_seal_b(launch,'e'*64)


def test_seal_source_hash_mutation_refused(tmp_path):
    launch=sealed(tmp_path,evidence());launch['authorization']['source_snapshot_sha256']='f'*64
    with pytest.raises(ValueError,match='identity mismatch'):
        validate_seal_b(launch,'e'*64)


def complete_launch(tmp_path, monkeypatch, fault=None):
    """Validator-only synthetic provenance; no approval or production launch is created."""
    from grounded_norm_sft.interventions import gates
    from grounded_norm_sft.runtime import data_io, ledger
    from grounded_norm_sft.interventions.cache import digest
    from grounded_norm_sft.schedules import build_training_schedule
    from grounded_norm_sft.io_utils import read_json
    def artifact(name, value):
        path=tmp_path/(name+'.json');write_once_json(path,value)
        return dict(path=str(path),sha256=sha256_file(path))
    launch=sealed(tmp_path,evidence())
    from test_interventions_cli import linked_approval_fixture
    approval, approval_path, approval_sha = linked_approval_fixture(tmp_path,
        {'hybrid_train': dict(max_su=2, max_wall_minutes=60)})
    launch['authorization'].update(approval_path=str(approval_path),approval_sha256=approval_sha)
    launch['data']=dict(normlens_manifest='TEST_MOCK_ONLY',normlens_manifest_sha256='a'*64,
                        normbank_manifest='TEST_MOCK_ONLY',normbank_manifest_sha256='b'*64)
    seal=read_json(launch['seal_b']['path'],verify=True)
    seal.update(selected_core_arms=['H-T','H-R'],comparison_role='targeted_random_comparison',
                schedule_sha256=digest(build_training_schedule(['nl'],['nb'],17,3,'H-T')))
    native=evidence();native.update(evidence_kind='supplied_frozen_base',
        cache_index_sha256=launch['dev_cache_index_sha256'],donor_sources_sha256='d'*64)
    seal['artifacts']['potency']=artifact('native-kind-synthetic-test-only',native)
    receipt=artifact('synthetic-measurements',dict(fixture_mode=True,not_production_acceptance=True))
    arms={arm:dict(schedule_sha256=digest(build_training_schedule(['nl'],['nb'],17,3,arm)),
        complete_update_seconds=1.,cache_seconds=1.,native_dev_seconds=1.,c2_seconds=1.,io_seconds=1.,
        measurement_artifacts=[dict(receipt)]) for arm in ['H-T','H-R']}
    feasibility=dict(schema='gn_hybrid_runtime_feasibility_v1',source_snapshot_sha256='b'*64,
        runtime_pins_sha256='e'*64,epochs=3,contingency_fraction=.25,selected_core_arms=['H-T','H-R'],
        approval_sha256=approval_sha,allocated_su=1.,allocated_wall_seconds=1800.,arms=arms)
    if fault=='selected_arm':del feasibility['arms']['H-R']
    if fault=='budget':feasibility.update(allocated_su=3.,allocated_wall_seconds=5400.)
    if fault=='measurement_hash':feasibility['arms']['H-T']['measurement_artifacts'][0]['sha256']='0'*64
    seal['artifacts']['runtime_feasibility']=artifact('full-feasibility',feasibility)
    names={'native_inventory_alignment','source_algebra','prefix_isolation','endpoint_gradients',
           'checkpointing_sequential_equivalence','same_environment_resume','native_disabled_repeats',
           'bf16_native_reference'}
    acceptance=dict(source_snapshot_sha256='b'*64,runtime_pins_sha256='e'*64,
        checks={name:dict(exit_code=0,command='SYNTHETIC_VALIDATOR_TEST_ONLY',
                         measurements=dict(fixture_only=1),evidence=dict(receipt)) for name in names})
    if fault=='acceptance':acceptance['checks']['endpoint_gradients']['exit_code']=1
    seal['artifacts']['acceptance']=artifact('full-acceptance',acceptance)
    launch['seal_b']=artifact('full-seal',seal)
    monkeypatch.setattr(data_io,'load_normlens',lambda *a:[dict(example_id='nl',split='train')])
    monkeypatch.setattr(data_io,'load_normbank',lambda *a:[dict(example_id='nb',split='train')])
    return launch


def test_full_seal_validator_schema_reaches_acceptance_end(tmp_path,monkeypatch):
    launch=complete_launch(tmp_path,monkeypatch)
    seal,artifacts=validate_seal_b(launch,'e'*64)
    assert seal['selected_core_arms']==['H-T','H-R']
    assert set(artifacts)=={'train_cache','dev_cache','potency','runtime_feasibility','acceptance'}


@pytest.mark.parametrize('fault,match',[
    ('selected_arm','selected arms'),('budget','phase budget'),
    ('measurement_hash','measurement evidence changed'),('acceptance','missing measured acceptance')])
def test_full_seal_feasibility_and_acceptance_refusals(tmp_path,monkeypatch,fault,match):
    launch=complete_launch(tmp_path,monkeypatch,fault)
    with pytest.raises(ValueError,match=match):validate_seal_b(launch,'e'*64)


def test_seal_b_rejects_nonfrozen_seed(tmp_path):
    from grounded_norm_sft.io_utils import read_json
    launch=sealed(tmp_path,evidence())
    seal=read_json(launch['seal_b']['path'],verify=True)
    seal['seed']=19
    path=tmp_path/'wrong-seed.json';write_once_json(path,seal)
    launch.update(seed=19,seal_b=dict(path=str(path),sha256=sha256_file(path)))
    with pytest.raises(ValueError,match='supported arm'):
        validate_seal_b(launch,'e'*64)
