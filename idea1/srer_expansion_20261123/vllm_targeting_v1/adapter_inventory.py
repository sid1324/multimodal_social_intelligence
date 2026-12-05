"""No torch/import/install: inventory saved safetensors, including archived exports."""
import argparse, json, struct, hashlib, tarfile
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('path',type=Path);a=ap.parse_args()
def inspect(f,name):
    n=struct.unpack('<Q',f.read(8))[0]
    if n>16*1024*1024:raise ValueError('Unreasonable safetensors header')
    header=json.loads(f.read(n)); tensors={k:v for k,v in header.items() if k!='__metadata__'}
    modules={k.split('.lora_')[0] for k in tensors}
    print(json.dumps({'file':name,'tensor_count':len(tensors),'module_count':len(modules),'dtypes':sorted({v['dtype'] for v in tensors.values()}),'projection_names':sorted({k.split('.')[-1] for k in modules}),'header_sha256':hashlib.sha256(json.dumps(header,sort_keys=True).encode()).hexdigest(),'keys':sorted(tensors)},indent=2))
if tarfile.is_tarfile(a.path):
    with tarfile.open(a.path) as t:
        found=[m for m in t.getmembers() if m.name.endswith('adapter_model.safetensors')]
        if not found:raise ValueError('No adapter in archive')
        for m in found:
            with t.extractfile(m) as f:inspect(f,m.name)
else:
    with a.path.open('rb') as f:inspect(f,str(a.path))
