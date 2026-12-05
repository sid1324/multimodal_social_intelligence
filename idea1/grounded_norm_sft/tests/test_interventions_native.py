"""CPU-only pinned native endpoint/gradient evidence; no pretrained assets."""
import pytest

torch = pytest.importorskip("torch")
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from grounded_norm_sft.runtime import pins
from grounded_norm_sft.interventions import delta_endpoint, full_attention_endpoint, interpolate
from grounded_norm_sft.interventions.scope import one_site


@pytest.fixture(autouse=True, scope="module")
def pinned():
    p = pins.load_pins()[0]
    pins.verify_transformers(p)
    pins.verify_imported_modeling_module(p)


def tensors():
    torch.manual_seed(19)
    q, k, v = [torch.randn(1, 8, 2, 4, requires_grad=True) for _ in range(3)]
    g = (-torch.rand(1, 8, 2)).requires_grad_()
    beta = torch.rand(1, 8, 2, requires_grad=True)
    z = torch.randn_like(v, requires_grad=True)
    source = torch.tensor([[False, True, True, False, False, False, False, False]])
    rows = torch.tensor([[False] * 5 + [True] * 3])
    return q, k, v, g, beta, z, source, rows


@pytest.mark.parametrize("eta", [0, 0.25])
def test_delta_native_clean_output_and_gradient_parity(eta):
    q, k, v, g, beta, z, source, rows = tensors()
    norm = native.Qwen3_5RMSNormGated(4, eps=3e-6)
    proj = torch.nn.Linear(8, 6, bias=False)
    # An empty source verifies native no-op independently of interpolation.
    source = torch.zeros_like(source)
    y, _ = native.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta,
                                              use_qk_l2norm_in_kernel=True)
    expected = proj(norm(y.reshape(-1, 4), z.reshape(-1, 4)).reshape(1, 8, 8))
    actual = delta_endpoint(q, k, v, g, beta, z, source=source, rows=rows,
                            norm=norm, out_proj=proj, kernel=native.torch_chunk_gated_delta_rule, eta=eta)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (q, k, v, g, beta, z, norm.weight, proj.weight)
    a = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), inputs)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)


def test_delta_source_decomposition_against_native_recurrent():
    q, k, v, g, beta, z, source, rows = tensors()
    norm = native.Qwen3_5RMSNormGated(4)
    proj = torch.nn.Linear(8, 6, bias=False)
    actual = delta_endpoint(q, k, v, g, beta, z, source=source, rows=rows,
                            norm=norm, out_proj=proj, kernel=native.torch_chunk_gated_delta_rule)
    def recurrent(vv):
        y, _ = native.torch_recurrent_gated_delta_rule(q, k, vv, g=g, beta=beta,
                                                     use_qk_l2norm_in_kernel=True)
        return proj(norm(y.reshape(-1, 4), z.reshape(-1, 4)).reshape(1, 8, 8))
    expected = interpolate(recurrent(v), recurrent(v.masked_fill(source[..., None, None], 0)), rows)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    inputs = (q, k, v, g, beta, z, norm.weight, proj.weight)
    ga = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    gb = torch.autograd.grad(expected.square().sum(), inputs)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, rtol=3e-4, atol=3e-5)


def test_fa_native_eager_coefficients_gradient_parity():
    q, k, v, _, _, _, source, rows = tensors()
    from types import SimpleNamespace
    module = SimpleNamespace(num_key_value_groups=1, training=False)
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    mask = torch.full((8, 8), float('-inf')).triu(1)
    clean, weights = native.eager_attention_forward(module, q, k, v, mask, scaling=0.5)
    gate = torch.randn(1, 8, 8, requires_grad=True)
    proj = torch.nn.Linear(8, 6, bias=False)
    actual = full_attention_endpoint(clean, weights, v, gate, source=source, rows=rows,
                                     num_key_value_groups=1, repeat_kv=native.repeat_kv, out_proj=proj)
    excluded, _ = native.eager_attention_forward(module, q, k, v.masked_fill(source[:, None, :, None], 0),
                                                mask, scaling=0.5)
    def transform(y):
        return proj(y.reshape(1, 8, 8) * gate.sigmoid())
    expected = interpolate(transform(clean), transform(excluded), rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (q, k, v, gate, proj.weight)
    ga = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    gb = torch.autograd.grad(expected.square().sum(), inputs)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)


def test_literal_disabled_and_exception_restoration():
    x = torch.randn(1, 3, 4)
    assert interpolate(x, None, None, eta=0) is x
    module = torch.nn.Linear(4, 4)
    original = module.forward.__func__
    with pytest.raises(RuntimeError, match="fixture"):
        with one_site(module, lambda native, x: native(x), arm="H-T"):
            with pytest.raises(RuntimeError, match="one SRER"):
                with one_site(module, lambda native, x: native(x), arm="H-T"):
                    pass
            raise RuntimeError("fixture")
    assert "forward" not in module.__dict__
    assert module.forward.__func__ is original
    with pytest.raises(Exception, match="training is stopped"):
        with one_site(module, None, arm="H-Rmatch"):
            pass


def test_disabled_dispatch_never_enters_custom_path():
    from grounded_norm_sft.interventions.scope import dispatch
    sentinel = object()
    def native_call(x):
        assert x is sentinel
        return x
    def forbidden(x):
        raise AssertionError("custom path entered")
    assert dispatch(native_call, forbidden, sentinel, eta=0) is sentinel
    assert dispatch(native_call, forbidden, sentinel, enabled=False) is sentinel


def test_bfloat16_fp32_interpolation_and_unchanged_rows():
    clean = torch.tensor([[[1.0078125], [0.00390625]]], dtype=torch.bfloat16)
    excluded = torch.tensor([[[-0.9921875], [1.]]], dtype=torch.bfloat16)
    rows = torch.tensor([[True, False]])
    actual = interpolate(clean, excluded, rows)
    expected = (clean.float() + .25 * (excluded.float() - clean.float())).to(clean.dtype)
    assert torch.equal(actual[:, 0], expected[:, 0])
    assert torch.equal(actual[:, 1], clean[:, 1])


def test_nonfinite_hard_stop():
    clean = torch.ones(1, 2, 3)
    excluded = torch.full_like(clean, float('nan'))
    with pytest.raises(FloatingPointError):
        interpolate(clean, excluded, torch.ones(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("arm", ["H-T", "H-R", "F-T", "D-T"])
def test_registered_intervention_scopes(arm):
    module = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)
    expected = module(x)
    with one_site(module, lambda native, x: native(x), arm=arm):
        torch.testing.assert_close(module(x), expected)
    assert "forward" not in module.__dict__


def test_baseline_scope_refused():
    with pytest.raises(ValueError, match="only intervention"):
        with one_site(torch.nn.Linear(2, 2), None, arm="B1"):
            pass


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("eta", [-.25, .1, .5, float('nan')])
def test_invalid_eta_refused_before_native_kernels(empty, eta):
    q, k, v, g, beta, z, source, rows = tensors()
    if empty:
        source = torch.zeros_like(source)
    def forbidden(*args, **kwargs):
        raise AssertionError("native work before eta validation")
    with pytest.raises(ValueError, match="eta"):
        delta_endpoint(q, k, v, g, beta, z, source=source, rows=rows,
                       norm=forbidden, out_proj=forbidden, kernel=forbidden, eta=eta)
    with pytest.raises(ValueError, match="eta"):
        full_attention_endpoint(v, None, v.transpose(1, 2), None,
                                source=source, rows=rows, num_key_value_groups=1,
                                repeat_kv=forbidden, out_proj=forbidden, eta=eta)


@pytest.mark.parametrize("scale", [1., 1e-4])
def test_bfloat16_native_delta_endpoint_recurrent_agreement(scale):
    q, k, v, g, beta, z, source, rows = tensors()
    q, k, v, beta, z = [(x.detach().to(torch.bfloat16)).requires_grad_()
                         for x in (q, k, v * scale, beta, z)]
    norm = native.Qwen3_5RMSNormGated(4, eps=3e-6).to(torch.bfloat16)
    proj = torch.nn.Linear(8, 6, bias=False).to(torch.bfloat16)
    actual = delta_endpoint(q, k, v, g, beta, z, source=source, rows=rows,
                            norm=norm, out_proj=proj, kernel=native.torch_chunk_gated_delta_rule)
    def transform(vv):
        y, _ = native.torch_recurrent_gated_delta_rule(q, k, vv, g=g, beta=beta,
                                                     use_qk_l2norm_in_kernel=True)
        return proj(norm(y.reshape(-1, 4), z.reshape(-1, 4)).reshape(1, 8, 8))
    expected = interpolate(transform(v), transform(v.masked_fill(source[..., None, None], 0)), rows)
    torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)
    error = (actual.float() - expected.float()).square().mean().sqrt()
    rms = expected.float().square().mean().sqrt().clamp_min(1e-8)
    assert error / rms <= .02
    inputs = (q, k, v, g, beta, z, norm.weight, proj.weight)
    ga = torch.autograd.grad(actual.float().square().sum(), inputs, retain_graph=True)
    gb = torch.autograd.grad(expected.float().square().sum(), inputs)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, rtol=.05, atol=.05)
        error = (a.float() - b.float()).square().mean().sqrt()
        rms = b.float().square().mean().sqrt().clamp_min(1e-8)
        assert error / rms <= .05
