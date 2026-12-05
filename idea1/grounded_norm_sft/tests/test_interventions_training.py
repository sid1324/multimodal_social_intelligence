"""Native CPU orchestration fixtures never enter production launch authority."""
from pathlib import Path
import pytest
from grounded_norm_sft.interventions.training import train_model
from grounded_norm_sft.interventions.fixture import training_fixture as make
from grounded_norm_sft.io_utils import read_json


def test_native_train_pending_c2_resume_without_clean_reforwards(tmp_path,monkeypatch):
    from grounded_norm_sft.interventions import manipulation
    from grounded_norm_sft.interventions.pipeline import BudgetExpired
    model,trainer,dev,budget = make(tmp_path)
    original = manipulation.run
    calls = []
    def interrupted(*args, **kwargs):
        calls.append(kwargs['checkpoint_sha256'])
        if len(calls) == 2:
            raise BudgetExpired('fixture interruption after clean epoch dev')
        return original(*args, **kwargs)
    monkeypatch.setattr(manipulation,'run',interrupted)
    result = train_model(model,trainer,dev,tmp_path/'run',budget=budget,update_reserve_s=.01,dev_reserve_s=.01)
    assert result['status']=='paused' and result['pending_dev_epoch']==0
    assert result['c2']['status']=='UNAVAILABLE'
    # New process/model/trainer at original initialization; checkpoint resume restores trained weights.
    model,t2,d2,b2 = make(tmp_path)
    # C2 creates its own NativeForward; intercept only the existing clean-dev instance.
    d2.native = type('NoClean',(),dict(__call__=lambda *args: (_ for _ in ()).throw(AssertionError('extra clean dev forward'))))()
    result = train_model(model,t2,d2,tmp_path/'run',budget=b2,resume=True,max_updates=0,
                         update_reserve_s=.01,dev_reserve_s=.01)
    assert result['status']=='complete' and result['next_update']==1
    assert result['c2']['status']=='AVAILABLE'
    assert set(result['c2']['checkpoints'][0]['summary']['families'])=={'FA','D'}
    assert all(x['count']==32 for c in result['c2']['checkpoints'] for x in c['summary']['families'].values())
    assert len(result['c2']['checkpoints'])==2
    health = read_json(tmp_path/'run/dev/u00001/gate-health.json',verify=True)
    assert len(health['rows'])==32
    assert all(len(layers)==24 for layers in health['rows'].values())
    assert not any('forward' in m.__dict__ for m in model.modules())


def test_reduction_must_be_frozen_before_any_run(tmp_path):
    model,t,d,b = make(tmp_path)
    del t.identity['protocol']['checkpoint_reduction']
    with pytest.raises(ValueError,match='before training'):
        train_model(model,t,d,tmp_path/'run',budget=b,update_reserve_s=.01,dev_reserve_s=.01)
    assert not (tmp_path/'run/identity.json').exists()


@pytest.mark.parametrize('interrupt_offset', [2, 50])
def test_mid_window_budget_rollback_matches_uninterrupted(tmp_path, interrupt_offset):
    import random
    import numpy as np
    import torch
    from grounded_norm_sft.interventions.pipeline import BudgetExpired
    from grounded_norm_sft.runtime.checkpoint import capture_rng
    def seeded(path):
        random.seed(71); np.random.seed(71)
        return make(path, epochs=1, train_count=33)
    model,reference,unused,budget = seeded(tmp_path/'full')
    for u in range(reference.total_updates):
        reference.run_update(u)
    expected_rng_t,expected_rng_s = capture_rng()
    model,trainer,dev,budget = seeded(tmp_path/'partial')
    windows = [len(rows) for rows in trainer.updates]
    assert windows == [16,17]
    forwards,steps = [],[]
    check = budget.check
    def interrupted():
        check()
        if model.training:
            forwards.append(1)
            if len(forwards)==interrupt_offset:
                raise BudgetExpired('mid second window')
    budget.check=interrupted
    step=trainer.optimizer.step
    def counted_step(*args,**kwargs):
        steps.append(1)
        return step(*args,**kwargs)
    trainer.optimizer.step=counted_step
    result=train_model(model,trainer,dev,tmp_path/'partial/run',budget=budget,
                       update_reserve_s=.01,dev_reserve_s=.01)
    completed = 0 if interrupt_offset == 2 else 1
    assert result['status']=='paused' and result['next_update']==completed and len(steps)==completed
    assert all(p.grad is None for p in trainer.params)
    model,resumed,callback,new_budget=seeded(tmp_path/'partial')
    result=train_model(model,resumed,callback,tmp_path/'partial/run',budget=new_budget,resume=True,
                       update_reserve_s=.01,dev_reserve_s=.01)
    assert result['status']=='complete'
    for (name,p),(other,q) in zip(reference.named_params,resumed.named_params):
        assert name==other
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        for field in reference.optimizer.state[p]:
            torch.testing.assert_close(reference.optimizer.state[p][field],resumed.optimizer.state[q][field],rtol=0,atol=0)
    assert reference.scheduler.state_dict()==resumed.scheduler.state_dict()
    actual_rng_t,actual_rng_s=capture_rng()
    assert actual_rng_s==expected_rng_s
    for key in expected_rng_t:
        torch.testing.assert_close(actual_rng_t[key],expected_rng_t[key],rtol=0,atol=0)
    checkpoint=Path(result['checkpoint']['dir'])
    state=read_json(checkpoint/'state.json',verify=True)
    assert [r['ordinal'] for u in state['update_log'] for r in u['exposure']]==list(range(33))
    assert [(r['layer'],r['family']) for u in state['update_log'] for r in u['exposure']]==[
        (r['site_layer'],r['site_family']) for r in reference.schedule['rows']]
