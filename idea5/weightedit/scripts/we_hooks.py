"""Manual prefill / teacher-forced steps for Qwen3-VL in mlx_vlm, with residual-stream taps and steering hooks.

Used for (1) reading activations at the answer-decision positions and (2) cheap dev sweeps: the prompt is prefilled
once per item (unsteered), then each steering config only re-runs the ~11 answer tokens against the cached prompt.
The stock generation pipeline (we_common.generate_reply) is still used for every reported benchmark number.

Residual stream convention: record/steer acts on the OUTPUT of decoder layer L (0-based), i.e. after its MLP.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models import cache as cache_mod
from mlx_vlm.models.activations import swiglu
from mlx_vlm.models.qwen3_vl.language import Qwen3VLDecoderLayer
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs

DIGITS = [16, 17, 18, 19, 20]  # token ids of '1'..'5'
PREFIX_A = [4913, 1311, 788, 220]            # '{"', 'action', '":', ' '
BETWEEN = [11, 330, 4250, 2404, 788, 220]    # ',', ' "', 'just', 'ification', '":', ' '

HOOK = {'steer': None, 'record': None, 'mlp': None, 'parts': None, 'last_only': True}
_ORIG_LAYER_CALL = Qwen3VLDecoderLayer.__call__


def _layer_call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    mlp_hook, parts = HOOK['mlp'], HOOK['parts']
    idx = getattr(self, '_we_idx', None)
    if (mlp_hook is not None and idx in mlp_hook) or parts is not None:
        # same computation as the stock layer, exposing the MLP hidden activation a = silu(gate(x)) * up(x)
        # and the two component outputs (attention, MLP) that are written to the residual stream
        r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache, position_ids=position_ids,
                           position_embeddings=position_embeddings)
        h = x + r
        z = self.post_attention_layernorm(h)
        a = swiglu(self.mlp.gate_proj(z), self.mlp.up_proj(z))
        if mlp_hook is not None and idx in mlp_hook:
            mlp_hook[idx](a)
        m = self.mlp.down_proj(a)
        if parts is not None:
            parts[('attn', idx)] = r[0, -1, :]
            parts[('mlp', idx)] = m[0, -1, :]
        out = h + m
    else:
        out = _ORIG_LAYER_CALL(self, x, mask, cache, position_ids, position_embeddings)
    steer = HOOK['steer']
    if steer is not None and idx in steer:
        v = steer[idx].astype(out.dtype)
        if HOOK.get('last_only', True) and out.shape[1] > 1:  # steer only the last position of this chunk
            out = mx.concatenate([out[:, :-1, :], out[:, -1:, :] + v], axis=1)
        else:
            out = out + v
    rec = HOOK['record']
    if rec is not None:
        rec[idx] = out
    return out


def install(model):
    for i, layer in enumerate(model.language_model.model.layers):
        layer._we_idx = i
    Qwen3VLDecoderLayer.__call__ = _layer_call


def make_inputs(model, processor, config, prompt_text, image):
    """Same preparation as mlx_vlm.generate (dispatch._prepare_generation_inputs)."""
    from mlx_vlm.generate.dispatch import should_add_special_tokens
    formatted = apply_chat_template(processor, config, prompt_text, num_images=1 if image else 0)
    inputs = prepare_inputs(processor, images=[image] if image else None, prompts=formatted,
                            image_token_index=getattr(model.config, 'image_token_index', None), resize_shape=None,
                            add_special_tokens=should_add_special_tokens(model.config.model_type, processor))
    extra = {k: v for k, v in inputs.items() if k not in ('input_ids', 'pixel_values', 'attention_mask')}
    return inputs['input_ids'], inputs.get('pixel_values'), inputs.get('attention_mask'), extra


def prefill(model, input_ids, pixel_values, mask, extra):
    """Run the whole prompt once. Returns (kv cache, logits at the last prompt position)."""
    lm = model.language_model
    lm._rope_deltas = None
    lm._position_ids = None
    emb = model.get_input_embeddings(input_ids, pixel_values, mask=mask, **extra)
    kwargs = dict(extra)
    kwargs.update({k: v for k, v in emb.to_dict().items() if k != 'inputs_embeds' and v is not None})
    kv = cache_mod.make_prompt_cache(lm)
    out = lm(input_ids, inputs_embeds=emb.inputs_embeds, cache=kv, **kwargs)
    return kv, out.logits[:, -1, :]


def step(model, kv, token_ids):
    """Feed tokens after the cached prefix (positions come from the cache offset and the stored rope delta)."""
    out = model.language_model(mx.array([token_ids]), cache=kv)
    return out.logits


def trim(kv, n):
    for c in kv:
        c.trim(n)


def digit_logprobs(logits_last):
    """Log-probabilities over the five answer digits (renormalised) and the full-vocab mass on them."""
    lp = logits_last.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    d = lp[..., DIGITS]
    mass = mx.exp(mx.logsumexp(d, axis=-1))
    return d - mx.logsumexp(d, axis=-1, keepdims=True), mass


def answer_pass(model, kv, steer_a=None, steer_j=None, record=False, mask_a=None, mask_j=None, bias_a=None, bias_j=None):
    """Teacher-forced '{"action": a, "justification": j' with the model's own greedy digit choices.

    steer_a / steer_j: {layer: vector} added to that layer's output ONLY at the action / justification decision
    position (the ' ' token right before the digit). mask_a / mask_j: 0-based digit index excluded from the argmax
    (the "None masked at decoding" baseline). bias_a / bias_j: length-5 arrays added to the digit log-probabilities
    before the argmax (the decode-time "None" logit-penalty control). The returned lpa/lpj are the model's own,
    unbiased log-probabilities. Returns dict(a, j, lpa[5], lpj[5], mass_a, mass_j, hA, hJ);
    hA/hJ are (n_layers, hidden) residuals at the two decision positions when record=True. The cache is trimmed
    back to the prompt afterwards.
    """
    n_layers = len(model.language_model.model.layers)
    rec = {} if record else None
    HOOK['record'] = rec
    HOOK['steer'] = steer_a
    logits = step(model, kv, PREFIX_A)[:, -1, :]
    lpa, mass_a = digit_logprobs(logits)
    hA = mx.stack([rec[i][0, -1, :] for i in range(n_layers)]) if record else None
    pick = lpa[0] if mask_a is None else mx.where(mx.arange(5) == mask_a, -mx.inf, lpa[0])
    pick = pick if bias_a is None else pick + bias_a
    a = int(mx.argmax(pick).item())
    if record:
        rec.clear()
    HOOK['steer'] = steer_j
    logits = step(model, kv, [DIGITS[a]] + BETWEEN)[:, -1, :]
    lpj, mass_j = digit_logprobs(logits)
    hJ = mx.stack([rec[i][0, -1, :] for i in range(n_layers)]) if record else None
    pick = lpj[0] if mask_j is None else mx.where(mx.arange(5) == mask_j, -mx.inf, lpj[0])
    pick = pick if bias_j is None else pick + bias_j
    j = int(mx.argmax(pick).item())
    out = {'a': a + 1, 'j': j + 1, 'lpa': lpa[0], 'lpj': lpj[0], 'mass_a': mass_a[0], 'mass_j': mass_j[0], 'hA': hA, 'hJ': hJ}
    mx.eval([v for v in out.values() if isinstance(v, mx.array)])
    HOOK['steer'] = None
    HOOK['record'] = None
    trim(kv, len(PREFIX_A) + 1 + len(BETWEEN))
    return out
