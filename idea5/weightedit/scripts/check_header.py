"""CPU-only check that an edited checkpoint is a well-formed HF safetensors checkpoint (no MLX, no GPU).

Reads only the safetensors headers: tensor names and shapes must equal the base checkpoint's, dtypes must be BF16
everywhere except edits that EDIT.json says are stored in float32 (the task-arithmetic merges), and the metadata must
say format=pt so transformers accepts the files.
usage: check_header.py NAME
"""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'models/Qwen3-VL-8B-Instruct'


def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n))


def main():
    dest = ROOT / 'output/idea5-weightedit/checkpoints' / sys.argv[1]
    tensors = json.loads((dest / 'EDIT.json').read_text())['edited_tensors']
    # rank-2 edits are stored in bf16 (to_bf16.py); task-arithmetic edits stay float32
    edited = {t['tensor'] for t in tensors if t.get('stored_dtype') != 'bfloat16'}
    n_bf16_edits = len(tensors) - len(edited)
    f32, n = set(), 0
    for shard in sorted(BASE.glob('*.safetensors')):
        a, b = header(shard), header(dest / shard.name)
        meta = b.pop('__metadata__', {})
        a.pop('__metadata__', None)
        assert meta.get('format') == 'pt', meta
        assert set(a) == set(b), shard.name
        for k in a:
            n += 1
            assert a[k]['shape'] == b[k]['shape'], k
            if b[k]['dtype'] != a[k]['dtype']:
                assert b[k]['dtype'] == 'F32' and a[k]['dtype'] == 'BF16', (k, a[k]['dtype'], b[k]['dtype'])
                f32.add(k)
    assert f32 == edited, (sorted(f32 - edited)[:3], sorted(edited - f32)[:3])
    print(f'{sys.argv[1]}: {n} tensors, names and shapes equal base; {len(f32)} tensors are F32 (exactly the float32-stored edits); '
          f'{n_bf16_edits} edited tensors stored in BF16; metadata format=pt  HEADER_OK')


if __name__ == '__main__':
    main()
