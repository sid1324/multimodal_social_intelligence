"""Weight edits for Qwen3-VL-8B (MLX in memory, and edited checkpoints on disk in the original HF layout).

An edit is a dict  {mlx parameter name: float32 numpy delta with the weight's shape}  or, for low-rank edits,
{name: (left (out, k), right (k, in))} meaning delta = left @ right. New weight = float32(original bf16) + delta.
Edited tensors are stored as float32: the deltas are far below the bf16 spacing of the original weights, so adding
them in bf16 would round most of the edit away (rounding loss is measured by rounding_report()).
Checkpoints keep the HF tensor names and shard layout, so both mlx_vlm.load and transformers can read them; shards
without an edited tensor are APFS clones (cp -c) of the originals. The original files are never opened for writing.
"""
import json
import shutil
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import we_common as wc

LORA_SCALE = 32 / 16  # lora_alpha / r of the GRPO adapters


def hf_name(mlx_name):
    if mlx_name.startswith('language_model.model.'):
        return 'model.language_model.' + mlx_name[len('language_model.model.'):]
    if mlx_name.startswith('language_model.lm_head.'):
        return 'lm_head.' + mlx_name[len('language_model.lm_head.'):]
    raise ValueError(mlx_name)


def dense(delta):
    if isinstance(delta, tuple):
        return np.asarray(delta[0], np.float32) @ np.asarray(delta[1], np.float32)
    return np.asarray(delta, np.float32)


def load_lora(adapter_dir):
    """PEFT LoRA -> {mlx weight name: (B (out, r), A (r, in))} (unscaled)."""
    w = mx.load(str(Path(adapter_dir) / 'adapter_model.safetensors'))
    out = {}
    for k in w:
        if not k.endswith('lora_A.weight'):
            continue
        stem = k[len('base_model.model.'):-len('.lora_A.weight')]  # model.language_model.layers.N....
        assert stem.startswith('model.language_model.'), stem
        name = 'language_model.model.' + stem[len('model.language_model.'):] + '.weight'
        out[name] = (np.array(w[k.replace('lora_A', 'lora_B')].astype(mx.float32)), np.array(w[k].astype(mx.float32)))
    return out


def lora_edit(lora, alpha):
    """Edit dict for W + alpha * (lora_alpha / r) * B A."""
    return {name: (alpha * LORA_SCALE * B, A) for name, (B, A) in lora.items()}


def apply_in_memory(model, edit):
    """Returns the original arrays so the caller can restore them with restore()."""
    params = dict(tree_flatten(model.parameters()))
    orig, new = {}, []
    for name, delta in edit.items():
        w = params[name]
        orig[name] = w
        if isinstance(delta, tuple):
            d = mx.array(np.asarray(delta[0], np.float32)) @ mx.array(np.asarray(delta[1], np.float32))
        else:
            d = mx.array(np.asarray(delta, np.float32))
        new.append((name, w.astype(mx.float32) + d))
    model.update(tree_unflatten(new))
    mx.eval(model.parameters())
    return orig


def restore(model, orig):
    model.update(tree_unflatten(list(orig.items())))
    mx.eval(model.parameters())


def rounding_report(model, edit, max_tensors=4):
    """How much of each delta would survive if the edited weight were rounded back to bf16."""
    params = dict(tree_flatten(model.parameters()))
    rows = []
    for name in list(edit)[:max_tensors]:
        w = params[name].astype(mx.float32)
        d = mx.array(dense(edit[name]))
        realized = (w + d).astype(mx.bfloat16).astype(mx.float32) - w
        num = float((realized * d).sum().item())
        rows.append({'tensor': name, 'delta_fro': float(mx.sqrt((d * d).sum()).item()), 'weight_fro': float(mx.sqrt((w * w).sum()).item()),
                     'bf16_realized_fro': float(mx.sqrt((realized * realized).sum()).item()),
                     'bf16_cosine': num / (float(mx.sqrt((d * d).sum()).item()) * float(mx.sqrt((realized * realized).sum()).item()) + 1e-12),
                     'bf16_entries_changed': float((realized != 0).astype(mx.float32).mean().item())})
    return rows


def save_checkpoint(name, edit, meta):
    """Write output/idea5-weightedit/checkpoints/<name>/ with the edited tensors in float32."""
    dest = wc.CKPT / name
    dest.mkdir(parents=True, exist_ok=True)
    index = json.loads((wc.BASE / 'model.safetensors.index.json').read_text())
    by_shard = {}
    for mlx_name in edit:
        by_shard.setdefault(index['weight_map'][hf_name(mlx_name)], []).append(mlx_name)
    summary = []
    for src in sorted(wc.BASE.iterdir()):
        if src.is_dir():
            continue
        out = dest / src.name
        if src.suffix == '.safetensors' and src.name in by_shard:
            tensors = mx.load(str(src))
            for mlx_name in by_shard[src.name]:
                k = hf_name(mlx_name)
                d = dense(edit[mlx_name])
                assert tensors[k].shape == d.shape, (k, tensors[k].shape, d.shape)
                tensors[k] = tensors[k].astype(mx.float32) + mx.array(d)
                summary.append({'tensor': k, 'shape': list(d.shape), 'delta_fro': float(np.linalg.norm(d)),
                                'rank': int(edit[mlx_name][0].shape[1]) if isinstance(edit[mlx_name], tuple) else None})
            mx.save_safetensors(str(out), tensors, metadata={'format': 'pt'})
            del tensors
            mx.clear_cache()
        elif src.suffix == '.safetensors':
            if out.exists():
                out.unlink()
            subprocess.run(['cp', '-c', str(src), str(out)], check=True)  # APFS clone: no extra disk, original untouched
        else:
            shutil.copy(src, out)
    meta = dict(meta, base=str(wc.BASE), edited_tensors=summary, n_edited=len(summary),
                dtype_note='edited tensors float32, all other tensors unchanged bf16')
    (dest / 'EDIT.json').write_text(json.dumps(meta, indent=1))
    return dest
