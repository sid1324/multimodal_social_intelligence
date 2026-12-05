#!/bin/bash
#SBATCH --job-name=srer-port-inventory
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/srer_expansion_20261123/audit/gpu-check-local-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
nvidia-smi
# Read the immutable environment archive sequentially, then import from node-local disk.
SRER_LOCAL_ENV=$(mktemp -d /tmp/srer-inventory-${SLURM_JOB_ID}-XXXXXX)
trap 'rm -rf -- "$SRER_LOCAL_ENV"' EXIT
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
echo "SRER_STAGE_START $(date -u +%FT%TZ)"
timeout 600 tar -xf runtime_bundle.tar -C "$SRER_LOCAL_ENV"
echo "SRER_STAGE_DONE $(date -u +%FT%TZ)"
"$SRER_LOCAL_ENV/runtime/bin/python" -u - <<'PY' 
import json, importlib.metadata, hashlib, time
print('SRER_PYTHON_READY', flush=True)
started=time.monotonic()
import torch
print('SRER_TORCH_READY',time.monotonic()-started, flush=True)
import transformers
print('SRER_TRANSFORMERS_READY',time.monotonic()-started, flush=True)
from pathlib import Path
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
p = torch.cuda.get_device_properties(0)
x = torch.randn((1024,1024), device='cuda', dtype=torch.bfloat16, requires_grad=True)
y = (x @ x).float().square().mean()
y.backward()
torch.cuda.synchronize()
assert torch.isfinite(y) and torch.isfinite(x.grad).all()
print(json.dumps({'status':'inventory_and_bf16_backward_passed','gpu':p.name,'vram_bytes':p.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':transformers.__version__,'packages':{k:importlib.metadata.version(k) for k in ('torch','peft','accelerate','safetensors','transformers')},'modeling_sha256':hashlib.sha256((Path(transformers.__file__).parent/'models/qwen3_5/modeling_qwen3_5.py').read_bytes()).hexdigest(),'note':'Technical inventory only; no model training or SRER native acceptance.'}))
PY
