"""Real tiny native model, synthetic image, CPU-only callable training integration."""
from copy import deepcopy
import pytest
import torch
from test_interventions_reference import setup
from grounded_norm_sft.interventions.reference import acquire
from grounded_norm_sft.interventions.cache import build_record, write_record
from grounded_norm_sft.interventions.trainer import HybridTrainer
from grounded_norm_sft.runtime.train import B1Trainer
from grounded_norm_sft.runtime.lora import apply_lora, expected_counts
from grounded_norm_sft.schedules import build_training_schedule


def fixture(setup, tmp_path, arm='H-T', eta=.25, epochs=2, unsupported=False, trainable_base=False, dose_protocol=None):
    base, serializer, sample, ids, _ = setup
    s = deepcopy(sample)
    if unsupported:
        s.action_token_positions = []
    pins = {k: 'a'*64 for k in ('model_sha256', 'processor_sha256', 'template_sha256')}
    p = acquire(base, sample, alignment_ids=ids).probabilities
    record = build_record(s, p, pins=dict(pins, image_sha256='b'*64), alignment_ids=ids)
    path = write_record(tmp_path / 'cache', record)
    model = deepcopy(base)
    count = expected_counts(model.config.text_config.to_dict())['total']
    model, _ = apply_lora(model, 17, expected_total=count)
    model.train()
    if trainable_base:
        next(p for n, p in model.named_parameters() if 'lora_' not in n).requires_grad_(True)
    nb = serializer.normbank('bank', 'home', 'Run', '')
    schedule = build_training_schedule([s.example_id], ['bank'], 17, epochs, arm)
    trainer = HybridTrainer(model, schedule, {s.example_id: s}, {s.example_id: [.2, .3, .5]},
        {'bank': nb}, {'bank': [.3, .3, .4]}, cache_paths={s.example_id: path}, pins=pins,
        image_sha256={s.example_id: 'b'*64}, alignment_ids=ids,
        protocol_identity={'frozen_plan_sha256': 'c'*64, 'source_pin': 'synthetic'}, eta=eta,
        expected_lora_total=count, dose_protocol=dose_protocol)
    return trainer


def test_eta_zero_b1_gradient_and_loss(setup, tmp_path):
    h = fixture(setup, tmp_path, eta=0)
    b = B1Trainer(h.named_params, h.forward,
        build_training_schedule(['sample'], ['bank'], 17, 2, 'B1'), h.nl_in, h.nl_q, h.nb_in, h.nb_q)
    hn, ht = h.window_loss_terms(h.updates[0])
    grads = {n: p.grad.clone() for n, p in h.named_params}
    h.optimizer.zero_grad(set_to_none=True)
    bn, bt = b.window_loss_terms(b.updates[0])
    assert hn == bn and ht == bt
    for n, p in h.named_params:
        torch.testing.assert_close(grads[n], p.grad, rtol=0, atol=0)


@pytest.mark.parametrize('arm', ['H-T', 'H-R', 'F-T', 'D-T'])
def test_actual_update_and_cleanup(setup, tmp_path, arm):
    t = fixture(setup, tmp_path, arm=arm)
    before = {n: p.clone() for n, p in t.named_params}
    stats = t.run_update(0)
    assert stats['window_size'] == 1 and stats['duplicate_skips'] == 0
    assert t.scheduler.last_epoch == 1 and len(t.optimizer.state) == len(t.params)
    assert any(not torch.equal(before[n], p) for n, p in t.named_params)
    assert not any('forward' in m.__dict__ for m in t.model.modules())
    assert all(p.grad is None for p in t.params)


def test_unsupported_full_weight_and_consumed_ordinal(setup, tmp_path):
    t = fixture(setup, tmp_path, unsupported=True)
    stats = t.run_update(0)
    assert stats['duplicate_skips'] == 1
    assert stats['exposure'][0]['ordinal'] == 0 and stats['supported_sites'] == {}
    assert stats['loss'] == stats['mean_ce_normlens'] + .25 * stats['mean_ce_normbank']
    assert t.run_update(1)['exposure'][0]['ordinal'] == 1


def test_exact_resume_and_clean_dev(setup, tmp_path):
    uninterrupted = fixture(setup, tmp_path / 'full')
    for u in range(2):
        uninterrupted.run_update(u)
    first = fixture(setup, tmp_path / 'paused')
    def dev(epoch, ck):
        assert not any('forward' in m.__dict__ for m in first.model.modules())
        return {'cond_nll': 1.}
    run = first.training_run(tmp_path / 'run', dev)
    run.open(False)
    assert run.run(max_updates=1)['status'] == 'paused'
    resumed = fixture(setup, tmp_path / 'fresh')
    continuation = resumed.training_run(tmp_path / 'run', lambda e, ck: {'cond_nll': 1.})
    continuation.open(True)
    assert continuation.next_update == 1
    assert continuation.run()['status'] == 'complete'
    for (_, p), (_, q) in zip(uninterrupted.named_params, resumed.named_params):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert uninterrupted.scheduler.state_dict() == resumed.scheduler.state_dict()
    for p, q in zip(uninterrupted.params, resumed.params):
        for key in uninterrupted.optimizer.state[p]:
            torch.testing.assert_close(uninterrupted.optimizer.state[p][key], resumed.optimizer.state[q][key], rtol=0, atol=0)
    assert [x['exposure'][0]['ordinal'] for x in continuation.log] == [0, 1]


def test_checkpoint_recomputation_and_exception_cleanup(setup, tmp_path):
    t = fixture(setup, tmp_path)
    t.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert t.run_update(0)['duplicate_skips'] == 0
    s = t.nl_in['sample']
    support = t.records['sample']['payload']['support']
    with pytest.raises(RuntimeError, match='deliberate'):
        with t.forward.perturbed(s, support, t.updates[1][0], arm=t.arm, eta=t.eta):
            raise RuntimeError('deliberate')
    assert not any('forward' in m.__dict__ for m in t.model.modules())


def test_bound_inputs_caches_schedule_and_resume_identity_refuse_mutation(setup, tmp_path):
    t = fixture(setup, tmp_path / 'input')
    t.nl_in['sample'].model_inputs['pixel_values'][0, 0] += 1
    with pytest.raises(ValueError, match='serialized input changed'):
        t.run_update(0)
    t = fixture(setup, tmp_path / 'support')
    t.records['sample']['payload']['support']['targeted'] = []
    with pytest.raises(ValueError, match='support cache or schedule'):
        t.run_update(0)
    t = fixture(setup, tmp_path / 'schedule')
    t.schedule['rows'][0]['site_layer'] = 0
    with pytest.raises(ValueError, match='support cache or schedule'):
        t.run_update(0)
    t = fixture(setup, tmp_path / 'updates')
    t.updates[0][0]['site_layer'] = 0
    with pytest.raises(ValueError, match='update rows changed'):
        t.run_update(0)
    t = fixture(setup, tmp_path / 'targets')
    t.nl_q['sample'][0] = .9
    with pytest.raises(ValueError, match='training targets changed'):
        t.run_update(0)
    t = fixture(setup, tmp_path / 'run-cache')
    run = t.training_run(tmp_path / 'run', lambda e, ck: {'cond_nll': 1.})
    run.open(False)
    run.run(max_updates=1)
    fresh = fixture(setup, tmp_path / 'fresh-cache', arm='H-R')
    with pytest.raises(Exception, match='identity differs'):
        fresh.training_run(tmp_path / 'run', lambda e, ck: {'cond_nll': 1.}).open(True)


def test_both_families_and_checkpoint_gradient_parity(setup, tmp_path):
    plain = fixture(setup, tmp_path / 'plain', epochs=4)
    checked = fixture(setup, tmp_path / 'checked', epochs=4)
    checked.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert {row['site_family'] for row in plain.schedule['rows']} == {'FA', 'D'}
    for u in range(4):
        a, b = plain.run_update(u), checked.run_update(u)
        assert a['exposure'] == b['exposure']
    for (_, p), (_, q) in zip(plain.named_params, checked.named_params):
        torch.testing.assert_close(p, q, atol=5e-5, rtol=5e-4)


def test_inventory_rejects_trainable_base(setup, tmp_path):
    with pytest.raises(Exception, match='outside the LoRA scope'):
        fixture(setup, tmp_path, trainable_base=True)
