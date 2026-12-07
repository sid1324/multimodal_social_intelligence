"""Store the edited tensors of a rank-2 (steering / orthogonalization) checkpoint in bf16 instead of float32.

Why: a float32 matrix in the middle of a bf16 model makes MLX promote every later activation to float32 and re-cast
the bf16 weights of all later layers on each forward pass (about 2x slower), and it makes the edited model run in
different numerics from the base. These edits are large enough to survive rounding (cosine with the intended update
above 0.998), so the checkpoint becomes an ordinary all-bf16 checkpoint that any loader can read at any dtype.
NOT for the task-arithmetic checkpoints: their deltas are below bf16 resolution and must stay float32.
Records, per tensor, the cosine between the realised update round_bf16(W + delta) - W and the intended delta.
usage: to_bf16.py NAME [NAME ...]
"""
import json
import sys

import mlx.core as mx
import numpy as np

import we_common as wc

mx.set_default_device(mx.cpu)


def main():
    for name in sys.argv[1:]:
        dest = wc.CKPT / name
        meta = json.loads((dest / 'EDIT.json').read_text())
        assert 'task arithmetic' not in meta['method'], 'task-arithmetic deltas do not survive bf16'
        index = json.loads((wc.BASE / 'model.safetensors.index.json').read_text())['weight_map']
        by_shard = {}
        for t in meta['edited_tensors']:
            by_shard.setdefault(index[t['tensor']], []).append(t)
        for shard, tensors in by_shard.items():
            base = mx.load(str(wc.BASE / shard))
            cur = mx.load(str(dest / shard))
            for t in tensors:
                k = t['tensor']
                assert cur[k].dtype == mx.float32, (k, cur[k].dtype)
                w = np.array(base[k].astype(mx.float32)).astype(np.float64)
                intended = np.array(cur[k]).astype(np.float64) - w
                rounded = cur[k].astype(mx.bfloat16)
                realised = np.array(rounded.astype(mx.float32)).astype(np.float64) - w
                t['stored_dtype'] = 'bfloat16'
                t['bf16_cosine_realised_vs_intended'] = float((realised * intended).sum() / (np.linalg.norm(realised) * np.linalg.norm(intended)))
                t['delta_fro_realised'] = float(np.linalg.norm(realised))
                cur[k] = rounded
            mx.eval(list(cur.values()))
            tmp = dest / (shard + '.tmp.safetensors')
            mx.save_safetensors(str(tmp), cur, metadata={'format': 'pt'})
            del cur, base
            tmp.replace(dest / shard)
        meta['dtype_note'] = ('edited tensors stored in bf16 (rounded from the float32 edit; cosine with the intended update recorded per tensor); '
                              'every tensor of this checkpoint is bf16, like the base')
        (dest / 'EDIT.json').write_text(json.dumps(meta, indent=1))
        (dest / 'VERIFY.json').unlink(missing_ok=True)
        print(name, 'stored in bf16; cosine realised vs intended:', [round(t['bf16_cosine_realised_vs_intended'], 5) for t in meta['edited_tensors']], flush=True)


if __name__ == '__main__':
    main()
