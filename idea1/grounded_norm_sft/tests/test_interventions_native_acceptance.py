"""Exercise the measured acceptance producer with actual tiny native CPU models."""
from pathlib import Path
import pytest
from grounded_norm_sft.interventions.native_acceptance import CHECKS, run_checks, validate_spec
from grounded_norm_sft.interventions.fixture import training_fixture
from grounded_norm_sft.io_utils import read_json


@pytest.mark.parametrize('eta',[.25,.5])
def test_measured_producer_cpu(tmp_path,eta):
    model,trainer,_,budget=training_fixture(tmp_path/'fixture',epochs=3)
    if eta==.5:
        from test_eta050_training import spec
        from grounded_norm_sft.interventions.eta050 import validate_protocol
        trainer.eta=eta
        trainer.dose_protocol=validate_protocol(spec())
        trainer.identity.update(eta=eta,dose_protocol=trainer.dose_protocol.as_dict())
    result=run_checks(trainer,output=tmp_path/'acceptance',
        identity=dict(source_snapshot_sha256='a'*64,runtime_pins_sha256='b'*64),
        budget=budget,fixture_mode=True)
    receipt=read_json(result['path'],verify=True)
    assert receipt['evidence_kind']=='tiny_native_fixture'
    assert set(receipt['checks'])==set(CHECKS)
    for check in receipt['checks'].values():
        assert check['measurements']
        assert read_json(check['evidence']['path'],verify=True)['fixture_mode'] is True
    resume=receipt['checks']['same_environment_resume']['measurements']
    assert resume['adapter']['max_abs_error']==0
    assert resume['optimizer']['max_abs_error']==0
    assert resume['rng']['max_abs_error']==0
    assert not any('forward' in m.__dict__ for m in model.modules())
    assert not list((tmp_path/'acceptance').rglob('*.safetensors'))


def test_bounded_explicit_spec():
    spec=dict(fixture_ids=['train-fixed'],normbank_fixture_id='bank-fixed',max_prompt_tokens=512,checks=list(CHECKS))
    validate_spec(spec)
    for key,value in [('checks',list(CHECKS)[:-1]),('max_prompt_tokens',513),('fixture_ids',['a','b'])]:
        with pytest.raises(ValueError):validate_spec(dict(spec,**{key:value}))
