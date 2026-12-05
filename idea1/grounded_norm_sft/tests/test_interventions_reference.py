"""CPU synthetic-image reference pipeline: actual pinned tiny native Qwen."""
from copy import deepcopy
import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from fake_processor import FakeProcessor
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.interventions.reference import acquire, ReferencePipeline
from grounded_norm_sft.interventions.cache import read_record
from grounded_norm_sft.interventions.selection import SystematicAlignmentFailure


class ImageProcessor(FakeProcessor):
    def __call__(self, *args, **kwargs):
        out = super().__call__(*args, **kwargs)
        if kwargs.get('images'):
            # Exact synthetic image patch data, deterministic across generic/action.
            out['mm_token_type_ids'] = [[int(i == self.tokenizer.convert_tokens_to_ids(self.image_token)) for i in out['input_ids'][0]]]
            out['pixel_values'] = torch.arange(16 * 24).reshape(16, 24).float() / 384
        return out


@pytest.fixture(scope='module')
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(21)
    serializer = Serializer(ImageProcessor(), visual_range=(1, 256))
    image = {'grid': (1, 4, 4)}
    s = serializer.normlens('sample', 'Run', image, text_only=False)
    ids = dict(image_token_id=serializer.image_token_id, vision_start_id=serializer.vision_start_id,
               vision_end_id=serializer.vision_end_id, merge_size=2)
    tc = Qwen3_5TextConfig(vocab_size=512, hidden_size=32, intermediate_size=40,
        num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=2, head_dim=4,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
        linear_num_value_heads=2, layer_types=['full_attention' if i % 4 == 3 else 'linear_attention' for i in range(32)],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000., 'partial_rotary_factor': .5}, use_cache=False)
    vc = Qwen3_5VisionConfig(depth=1, hidden_size=16, intermediate_size=24, num_heads=2,
        patch_size=2, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=32,
        num_position_embeddings=16)
    config = Qwen3_5Config(text_config=tc, vision_config=vc, image_token_id=ids['image_token_id'],
        vision_start_token_id=ids['vision_start_id'], vision_end_token_id=ids['vision_end_id'], video_token_id=511)
    config._attn_implementation = 'eager'
    model = native.Qwen3_5ForConditionalGeneration(config).requires_grad_(False).eval()
    for m in model.modules():
        if type(m) is native.Qwen3_5GatedDeltaNet:
            with torch.no_grad():
                m.A_log.fill_(-3.)
                m.dt_bias.fill_(-2.)
    return model, serializer, s, ids, image


def inputs(s):
    return {k: v if torch.is_tensor(v) else torch.tensor(v) for k, v in s.model_inputs.items()}


def test_native_equivalence_gate_order_and_no_grad(setup):
    model, _, s, ids, _ = setup
    module = next(m for m in model.modules() if type(m) is native.Qwen3_5Attention and m.layer_idx == 19)
    observed = {}
    def gate_hook(m, args, out):
        observed['gate'] = out.reshape(1, -1, 16, 8).chunk(2, -1)[1][0, s.completed_action_row].sigmoid().mean(-1)
    def p_hook(m, args, out):
        observed['p'] = out[1][0, :, s.completed_action_row].clone()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        before = model(**inputs(s), use_cache=False).logits
        before_one = model(**inputs(s), use_cache=False, logits_to_keep=1).logits
    h1, h2 = module.q_proj.register_forward_hook(gate_hook), module.register_forward_hook(p_hook)
    def logits_hook(m, args, output):
        observed['logits'] = output.logits.clone()
    h3 = model.register_forward_hook(logits_hook)
    try:
        result = acquire(model, s, alignment_ids=ids)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()
    with torch.no_grad():
        after = model(**inputs(s), use_cache=False).logits
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    torch.testing.assert_close(observed['logits'], before_one, rtol=0, atol=0)
    assert not observed['logits'].requires_grad
    torch.testing.assert_close(result.probabilities, observed['p'], rtol=0, atol=0)
    torch.testing.assert_close(torch.tensor(result.diagnostics['gate_mean_per_head']), observed['gate'])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
    deviation = (result.probabilities.double().sum(-1) - 1).abs().max().item()
    print(f'native FP32 maximum row mass deviation: {deviation:.12g}')
    from grounded_norm_sft.interventions.selection import select
    assert select(s, result.probabilities, **ids).supported
    with pytest.raises(ValueError, match='probabilities'):
        select(s, result.probabilities * .99, **ids)
    assert result.probabilities.shape == (16, len(s.input_ids))
    assert not result.probabilities.requires_grad
    assert not module._forward_hooks and not module.q_proj._forward_hooks
    assert not model.training and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert result.diagnostics['positions']['vision_boundaries'] == [s.image_positions[0]-1, s.image_positions[-1]+1]


def test_callable_pipeline_generic_reuse_and_cache_mismatch(setup, tmp_path):
    model, serializer, s, ids, image = setup
    pins = {k: 'a'*64 for k in ('model_sha256', 'processor_sha256', 'template_sha256')}
    pipeline = ReferencePipeline(model, serializer, tmp_path, pins=pins, alignment_ids=ids)
    first = pipeline.run(s, image_id='image', image=image, image_sha256='b'*64)
    second_s = serializer.normlens('second', 'Jump', image, text_only=False)
    second = pipeline.run(second_s, image_id='image', image=image, image_sha256='b'*64)
    assert first['action']['path'].exists() and first['generic']['path'].exists()
    assert first['action']['record']['payload']['support']['supported']
    assert second['generic']['reused'] and first['generic']['path'] == second['generic']['path']
    assert second['coverage']['supported'] == second['coverage']['total'] == 2
    expected = first['action']['record']['payload']['provenance']
    with pytest.raises(ValueError, match='provenance'):
        read_record(first['action']['path'], expected_provenance=dict(expected, model_sha256='c'*64))
    with pytest.raises(SystematicAlignmentFailure):
        pipeline.run(s, image_id='image', image=image, image_sha256='b'*64, systemic_alignment_failure=True)


def test_exception_restores_modes_and_hooks(setup):
    model, _, s, ids, _ = setup
    model.train()
    module = next(m for m in model.modules() if type(m) is native.Qwen3_5Attention and m.layer_idx == 19)
    broken = deepcopy(s)
    broken.model_inputs['pixel_values'] = torch.ones(1, 2)
    try:
        with pytest.raises((RuntimeError, ValueError)):
            acquire(model, broken, alignment_ids=ids)
        assert model.training and module.training
        assert not module._forward_hooks and not module.q_proj._forward_hooks
        assert not hasattr(model, '_srer_reference_active')
    finally:
        model.eval()


def test_frozen_base_and_backend_required(setup):
    model, _, s, ids, _ = setup
    p = next(model.parameters())
    p.requires_grad_(True)
    try:
        with pytest.raises(ValueError, match='frozen'):
            acquire(model, s, alignment_ids=ids)
    finally:
        p.requires_grad_(False)
    config = model.config.text_config
    old = config._attn_implementation
    config._attn_implementation = 'sdpa'
    try:
        with pytest.raises(ValueError, match='eager'):
            acquire(model, s, alignment_ids=ids)
    finally:
        config._attn_implementation = old


def test_unsupported_and_nonfinite_policy(setup, tmp_path):
    model, serializer, s, ids, image = setup
    pins = {k: 'a'*64 for k in ('model_sha256', 'processor_sha256', 'template_sha256')}
    pipeline = ReferencePipeline(model, serializer, tmp_path, pins=pins, alignment_ids=ids)
    empty = deepcopy(s)
    empty.example_id = 'empty'
    empty.action_token_positions = []
    result = pipeline.run(empty, image_id='image', image=image, image_sha256='b'*64)
    assert result['action']['record']['payload']['support']['clean_all_arms']
    assert result['coverage']['total'] == 1 and result['coverage']['supported'] == 0
    broken = deepcopy(s)
    broken.model_inputs['pixel_values'][0, 0] = float('nan')
    bad = acquire(model, broken, alignment_ids=ids)
    from grounded_norm_sft.interventions.selection import select
    assert select(broken, bad.probabilities, **ids).reason == 'nonfinite reference probabilities'


def test_image_mismatch_and_label_rejection(setup, tmp_path):
    model, serializer, s, ids, image = setup
    pins = {k: 'a'*64 for k in ('model_sha256', 'processor_sha256', 'template_sha256')}
    pipeline = ReferencePipeline(model, serializer, tmp_path, pins=pins, alignment_ids=ids)
    bad = deepcopy(s)
    bad.model_inputs['pixel_values'] = torch.zeros_like(bad.model_inputs['pixel_values'])
    with pytest.raises(ValueError, match='image mismatch'):
        pipeline.run(bad, image_id='image', image=image, image_sha256='b'*64)
    bad = deepcopy(s)
    bad.model_inputs['labels'] = torch.ones(1, len(s.input_ids), dtype=torch.long)
    with pytest.raises(ValueError, match='without labels'):
        acquire(model, bad, alignment_ids=ids)
