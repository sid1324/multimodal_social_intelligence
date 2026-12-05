"""Actual tiny pinned native models, CPU only and no pretrained assets."""
import pytest
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from grounded_norm_sft.interventions.native_adapters import native_site


def fixture_model():
    torch.manual_seed(76)
    config = Qwen3_5TextConfig(vocab_size=31, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
        linear_num_value_heads=2, layer_types=['linear_attention', 'full_attention'],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000., 'partial_rotary_factor': .5},
        use_cache=False)
    config._attn_implementation = 'eager'
    model = native.Qwen3_5ForCausalLM(config).train()
    # A controlled nondegenerate tiny recurrence (no claim of pretrained potency).
    with torch.no_grad():
        model.model.layers[0].linear_attn.A_log.fill_(-3.)
        model.model.layers[0].linear_attn.dt_bias.fill_(-2.)
    return model


def masks():
    return torch.tensor([[False, True, False, False, False, False]]), torch.tensor([[False]*4+[True]*2])


def site(model, family):
    layer = model.model.layers[0 if family == 'D' else 1]
    return layer.linear_attn if family == 'D' else layer.self_attn


@pytest.mark.parametrize('family', ['D', 'FA'])
@pytest.mark.parametrize('mode', ['empty', 'eta0', 'disabled'])
def test_native_noop_model_and_gradients(family, mode):
    model = fixture_model()
    module = site(model, family)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    source, rows = masks()
    expected = model(ids).logits
    expected_grad = torch.autograd.grad(expected.square().sum(), tuple(model.parameters()), allow_unused=True)
    if mode == 'empty':
        source.zero_()
    with native_site(module, arm='H-T', source=source, rows=rows,
                     eta=0 if mode == 'eta0' else .25, enabled=mode != 'disabled'):
        actual = model(ids).logits
        actual_grad = torch.autograd.grad(actual.square().sum(), tuple(model.parameters()), allow_unused=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip(actual_grad, expected_grad):
        if a is not None:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert 'forward' not in module.__dict__
    torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize('family', ['D', 'FA'])
def test_checkpoint_lora_and_native_restoration(family, tmp_path):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(fixture_model(), LoraConfig(r=2, lora_alpha=4,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv',
                        'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj']))
    import copy
    reference = copy.deepcopy(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    module = site(model.base_model.model, family)
    source, rows = masks()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    clean = model(ids).logits.detach()
    calls = []
    handle = module.register_forward_pre_hook(lambda *args: calls.append(1))
    with native_site(module, arm='H-T', source=source, rows=rows):
        logits = model(ids).logits
        torch.testing.assert_close(logits[:, :4], clean[:, :4], rtol=0, atol=0)
        assert not torch.equal(logits[:, 4:], clean[:, 4:])
        logits.square().sum().backward()
    handle.remove()
    assert len(calls) >= 2  # checkpoint backward re-enters the selected actual mixer
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in module.named_parameters() if 'lora_B' in n)
    with native_site(site(reference.base_model.model, family), arm='H-T', source=source, rows=rows):
        ref_logits = reference(ids).logits
        ref_logits.square().sum().backward()
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
    for (name, parameter), (ref_name, ref_parameter) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == ref_name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=0, atol=0)
    assert 'forward' not in module.__dict__
    torch.testing.assert_close(model(ids).logits, clean, rtol=0, atol=0)
    model.save_pretrained(tmp_path)
    assert (tmp_path / 'adapter_model.safetensors').exists()


@pytest.mark.parametrize('family', ['D', 'FA'])
def test_exception_cache_family_guards(family):
    model = fixture_model()
    module = site(model, family)
    source, rows = masks()
    with pytest.raises(RuntimeError, match='fixture'):
        with native_site(module, arm='H-R', source=source, rows=rows):
            raise RuntimeError('fixture')
    assert 'forward' not in module.__dict__
    with pytest.raises(ValueError, match='family'):
        with native_site(module, arm='F-T' if family == 'D' else 'D-T', source=source, rows=rows):
            pass
    with pytest.raises(Exception, match='training is stopped'):
        with native_site(module, arm='H-Rmatch', source=source, rows=rows):
            pass
    with native_site(module, arm='H-T', source=source, rows=rows):
        with pytest.raises(ValueError, match='uncached'):
            module(torch.randn(1, 6, 16), **({'cache_params': object()} if family == 'D'
                   else {'position_embeddings': None, 'attention_mask': None, 'past_key_values': object()}))


@pytest.mark.parametrize('family', ['D', 'FA'])
def test_empty_support_bypasses_custom_and_masks_fail_early(family, monkeypatch):
    import grounded_norm_sft.interventions.native_adapters as adapters
    model = fixture_model()
    module = site(model, family)
    source, rows = masks()
    def forbidden(*args, **kwargs):
        raise AssertionError('custom preprocessing entered')
    monkeypatch.setattr(adapters, '_delta' if family == 'D' else '_attention', forbidden)
    with native_site(module, arm='H-T', source=torch.zeros_like(source), rows=rows):
        model(torch.tensor([[1, 2, 3, 4, 5, 6]]))
    with native_site(module, arm='H-T', source=source.float(), rows=rows):
        with pytest.raises(ValueError, match='boolean'):
            model(torch.tensor([[1, 2, 3, 4, 5, 6]]))
